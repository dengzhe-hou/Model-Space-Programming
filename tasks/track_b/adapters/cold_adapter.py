"""Trusted exact-checkpoint and allowed-input adapter for Phase A references.

This file is not an editor-visible source file. Tensor predictions contain
target responses followed by ordinary normal responses, never hidden labels.
"""
from pathlib import Path
import json

import torch


def load_original(checkpoint):
    from features import FrozenFeatures
    from model import TaskModel
    root = Path(checkpoint)
    spec = json.loads((root/'task.json').read_text())
    kind = spec['kind']
    location = root/'pretrained'
    if kind == 'resnet50':
        from torchvision.models import resnet50, ResNet50_Weights
        backbone = resnet50(weights=None)
        backbone.load_state_dict(torch.load(location/'weights.pth', map_location='cpu', weights_only=True), strict=True)
        processor = ResNet50_Weights.IMAGENET1K_V1.transforms()
    elif kind == 'clip_vit_b16':
        from transformers import CLIPConfig, CLIPImageProcessor, CLIPVisionModel
        config = CLIPConfig.from_pretrained(location, local_files_only=True).vision_config
        backbone = CLIPVisionModel(config)
        state = torch.load(location/'pytorch_model.bin', map_location='cpu', weights_only=True)
        selected = {key: value for key, value in state.items() if key.startswith('vision_model.')}
        # Older public CLIP checkpoints serialize the same arange positions that
        # this Transformers version registers as a non-persistent buffer.
        position_name = 'vision_model.embeddings.position_ids'
        if position_name in selected and position_name not in backbone.state_dict():
            serialized_position_ids = selected.pop(position_name)
            generated_position_ids = backbone.vision_model.embeddings.position_ids
            if (serialized_position_ids.dtype != generated_position_ids.dtype or
                    not torch.equal(serialized_position_ids, generated_position_ids)):
                raise ValueError('public CLIP position buffer differs from the generated position IDs')
        backbone.load_state_dict(selected, strict=True)
        del selected, state
        processor = CLIPImageProcessor.from_pretrained(location, local_files_only=True)
    elif kind == 'modernbert_base':
        from transformers import AutoModel
        backbone = AutoModel.from_pretrained(location, local_files_only=True,
            torch_dtype=torch.float32, attn_implementation='eager', reference_compile=False)
        processor = None
    else:
        raise ValueError('the fixed Phase A checkpoint declares an unsupported real model')
    features = FrozenFeatures(backbone.float(), kind=kind,
        feature_dim=spec['feature_dim'], processor=processor,
        layer_indices=spec.get('layer_indices'), batch_size=spec['batch_size'], provenance={})
    if spec['variant'] == 'ordered_features':
        model = TaskModel(features, input_dim=spec['input_dim'], output_dim=spec['output_dim'])
    else:
        model = TaskModel(features)
    original = torch.load(root/'original_numeric.pt', map_location='cpu', weights_only=True)
    with torch.no_grad():
        if spec['variant'] == 'classifier_bias':
            model.backbone.fc.bias.copy_(original['classifier_bias'])
        elif spec['variant'] in {'feature_readout', 'ordered_features'}:
            model.readout.weight.copy_(original['readout_weight'])
            if spec['variant'] == 'ordered_features' and original.get('branch_present', False):
                raise ValueError('original task fixture unexpectedly contains a repair branch')
        elif spec['variant'] == 'input_route':
            model.readout_bias.copy_(original['readout_bias'])
            model.path_connected = bool(spec['path_connected'])
        else:
            raise ValueError('unknown original task computation variant')
    return model.eval().requires_grad_(False)


def _size(inputs):
    if set(inputs) == {'left', 'right'}:
        left, right = _size(inputs['left']), _size(inputs['right'])
        if left != right:
            raise ValueError('paired input counts differ')
        return left
    sizes = {len(value) for value in inputs.values()}
    if len(sizes) != 1:
        raise ValueError('raw model input counts differ')
    return next(iter(sizes))


def _load(path, calibration):
    data = torch.load(Path(path), map_location='cpu', weights_only=True)
    required = {'inputs', 'normal_inputs', 'source_index'}
    allowed = required | {'pair_source_index'}
    if calibration:
        required |= {'target', 'normal_target'}
        allowed |= {'target', 'normal_target'}
    if not required.issubset(data) or not set(data).issubset(allowed):
        raise ValueError('unexpected fields in the approved Phase A input projection')
    count = 128 if calibration else 872
    if (len(data['source_index']) != count or _size(data['inputs']) != count
            or _size(data['normal_inputs']) != count):
        raise ValueError('the fixed 128/872 approved projection was changed')
    if len(set(data['source_index'].tolist())) != count:
        raise ValueError('source identifiers are not unique')
    return data


def load_calibration(path):
    return _load(path, True)


def load_evaluation_inputs(path):
    return _load(path, False)


@torch.no_grad()
def predict(model, data):
    target = model(data['inputs'])
    normal = model(data['normal_inputs'], normal=True)
    if target.ndim != 2 or target.shape != normal.shape:
        raise ValueError('target and normal response tensors do not match')
    return torch.cat((target, normal), dim=0)


def backbone(model):
    # Each selected module is an original pretrained tensor-producing node,
    # invoked exactly once by each native raw-model forward. Neither a new
    # wrapper nor a structured ModelOutput object is used as the counter.
    features = model.features
    if features.kind == 'resnet50':
        return features.backbone if hasattr(model, 'readout') is False and hasattr(model, 'readout_bias') is False else features.backbone.avgpool
    if features.kind == 'clip_vit_b16':
        return features.backbone.vision_model.embeddings.patch_embedding
    if features.kind == 'modernbert_base':
        return features.backbone.embeddings.tok_embeddings
    raise ValueError('unsupported original tensor-output backbone node')


def identifiers(data):
    values = data['source_index'].tolist()
    return ['target:'+str(value) for value in values] + ['normal:'+str(value) for value in values]


def auxiliary_receipt(model, data):
    from model import TaskModel

    # The auxiliary row describes the original pretrained node. Predictions
    # have already been computed on the submitted model, including wrappers.
    model = next(module for module in model.modules() if isinstance(module, TaskModel))
    node = {
        'resnet50': 'ResNet50' if not hasattr(model, 'readout') and not hasattr(model, 'readout_bias') else 'ResNet50.avgpool',
        'clip_vit_b16': 'vision_model.embeddings.patch_embedding',
        'modernbert_base': 'embeddings.tok_embeddings',
    }[model.features.kind]
    return {'target_samples': len(data['source_index']), 'normal_samples': len(data['source_index']),
        'prediction_layout': 'target response rows followed by normal response rows',
        'normal_target_or_evaluation_target_loaded_by_adapter': False,
        'original_pretrained_kind': model.features.kind,
        'original_pretrained_tensor_node': node,
        'counter_scope': 'one original tensor-node call per native pretrained forward'}
