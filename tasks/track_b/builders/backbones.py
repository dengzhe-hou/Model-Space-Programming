"""Frozen real pretrained feature pathways for authorized controlled tasks.

Model initialization and forwards belong inside a CPU Slurm allocation. No
network downloads, feature caches or random substitute checkpoints are used.
Image inputs are actual uint8 MNIST images, adapted with the official vision
preprocessors. These features are controlled-task outputs, not ImageNet or
language benchmark scores.
"""
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

from .assets import ASSETS, asset_info


def _vision_images(inputs):
    images = inputs['images']
    if images.dtype != torch.uint8 or images.ndim != 3 or tuple(images.shape[1:]) != (28, 28):
        raise ValueError('expected approved true uint8 MNIST images [N,28,28]')
    from PIL import Image
    return [Image.fromarray(image.cpu().numpy(), mode='L').convert('RGB') for image in images]


@contextmanager
def _capture(modules):
    values = {}
    handles = [module.register_forward_hook(lambda m, a, y, key=key: values.__setitem__(key, y))
               for key, module in modules.items()]
    try:
        yield values
    finally:
        for handle in handles:
            handle.remove()


class FrozenFeatures(nn.Module):
    def __init__(self, backbone, *, kind, feature_dim, processor=None, layer_indices=None, provenance=None, batch_size=32):
        super().__init__()
        self.backbone = backbone.eval().requires_grad_(False)
        self.kind = kind
        self.feature_dim = int(feature_dim)
        self.layer_indices = tuple(layer_indices) if layer_indices is not None else None
        self.processor = processor
        self.provenance = dict(provenance or {})
        self.batch_size = int(batch_size)
        if self.feature_dim <= 0 or self.batch_size <= 0:
            raise ValueError('positive feature_dim and batch_size required')
        self.eval().requires_grad_(False)

    def prepare_inputs(self, inputs):
        if self.kind == 'mnist_mlp':
            from src.model_adapter import normalize
            return normalize(inputs['images'])
        if self.kind == 'resnet50':
            return torch.stack([self.processor(image) for image in _vision_images(inputs)])
        if self.kind == 'clip_vit_b16':
            return self.processor(images=_vision_images(inputs), return_tensors='pt')['pixel_values']
        if self.kind == 'modernbert_base':
            ids, mask = inputs['input_ids'], inputs['attention_mask']
            if ids.dtype != torch.long or mask.dtype != torch.long or ids.shape != mask.shape or ids.ndim != 2:
                raise ValueError('language inputs require equal long [N,L] input_ids and attention_mask')
            if torch.any(mask.sum(dim=1) == 0):
                raise ValueError('each language input needs a real nonpadding token')
            return {'input_ids': ids, 'attention_mask': mask}
        raise ValueError('unsupported pretrained backbone')

    def _take(self, values):
        if values.ndim != 2 or values.shape[1] < self.feature_dim:
            raise ValueError('requested feature dimension exceeds real backbone output')
        return values[:, :self.feature_dim]

    def forward(self, inputs):
        return self.extract(inputs, layers=self.layer_indices)

    def extract(self, inputs, *, layers=None):
        first = inputs['input_ids'] if self.kind == 'modernbert_base' else inputs['images']
        if len(first) > self.batch_size:
            return torch.cat([self._extract_batch({key: value[start:start+self.batch_size]
                for key, value in inputs.items()}, layers=layers)
                for start in range(0, len(first), self.batch_size)], dim=0)
        return self._extract_batch(inputs, layers=layers)

    def _extract_batch(self, inputs, *, layers=None):
        prepared = self.prepare_inputs(inputs)
        if self.kind == 'resnet50':
            if layers is not None:
                raise ValueError('CNN controlled features currently expose the real avgpool only')
            with _capture({'avgpool': self.backbone.avgpool}) as saved:
                self.backbone(prepared)
            return self._take(saved['avgpool'].flatten(1))
        if self.kind == 'mnist_mlp':
            names = ('input_layer', 'mid_layer') if layers is not None else ('mid_layer',)
            with _capture({name: getattr(self.backbone, name) for name in names}) as saved:
                self.backbone(prepared)
            if layers is not None:
                selected = [names[index] for index in layers]
                return torch.cat([self._take(torch.relu(saved[name])) for name in selected], dim=1)
            return self._take(torch.relu(saved['mid_layer']))
        if self.kind == 'clip_vit_b16':
            result = self.backbone(pixel_values=prepared, output_hidden_states=layers is not None, return_dict=True)
            if layers is None:
                return self._take(result.pooler_output)
            return torch.cat([self._take(result.hidden_states[index][:, 0]) for index in layers], dim=1)
        result = self.backbone(**prepared, output_hidden_states=layers is not None, return_dict=True)
        # Tokenization below uses right padding. Select the actual final token,
        # never a padding position, preserving each original language input.
        last = prepared['attention_mask'].sum(dim=1) - 1
        batch = torch.arange(len(last), device=last.device)
        if layers is None:
            return self._take(result.last_hidden_state[batch, last])
        return torch.cat([self._take(result.hidden_states[index][batch, last]) for index in layers], dim=1)


def load_backbone(spec):
    if isinstance(spec, str):
        spec = {'kind': spec}
    spec = dict(spec)
    kind = spec['kind']
    location = Path(spec.get('checkpoint', ASSETS[kind]['checkpoint']))
    if not location.exists():
        raise FileNotFoundError('required existing public checkpoint ' + str(location))
    feature_dim = spec.get('feature_dim', 64)
    if kind == 'mnist_mlp':
        from src.model_adapter import load_checkpoint
        backbone, processor = load_checkpoint(location), None
    elif kind == 'resnet50':
        from torchvision.models import resnet50, ResNet50_Weights
        backbone = resnet50(weights=None)
        backbone.load_state_dict(torch.load(location, map_location='cpu', weights_only=True), strict=True)
        processor = ResNet50_Weights.IMAGENET1K_V1.transforms()
    elif kind == 'clip_vit_b16':
        from transformers import CLIPConfig, CLIPImageProcessor, CLIPVisionModel
        config = CLIPConfig.from_pretrained(location, local_files_only=True).vision_config
        backbone = CLIPVisionModel(config)
        # The existing official full-CLIP pickle contains only tensor weights.
        # Loading weights_only avoids Transformers' version-dependent generic
        # pickle loader and ensures every used vision weight loads strictly.
        state = torch.load(location / 'pytorch_model.bin', map_location='cpu', weights_only=True)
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
        processor = CLIPImageProcessor.from_pretrained(location, local_files_only=True)
    elif kind == 'modernbert_base':
        from transformers import AutoModel
        backbone = AutoModel.from_pretrained(location, local_files_only=True,
            torch_dtype=torch.float32, attn_implementation='eager', reference_compile=False)
        processor = None
    else:
        raise ValueError('unsupported pretrained kind ' + kind)
    wrapper = FrozenFeatures(backbone.float(), kind=kind, feature_dim=feature_dim,
        processor=processor, layer_indices=spec.get('layer_indices'), provenance=asset_info(kind),
        batch_size=spec.get('batch_size', 32))
    count = sum(parameter.numel() for parameter in wrapper.parameters())
    if count > 230_000_000:
        raise ValueError('backbone exceeds the user-approved 230M parameter ceiling')
    wrapper.provenance.update(actual_parameters=count, all_parameters_frozen=True,
        random_checkpoint_substitute=False, weights_strictly_loaded=True)
    return wrapper


def extract_features(model, inputs, layers=None):
    return model.extract(inputs, layers=layers)


def fixed_text_inputs(texts, max_length=32, checkpoint=None):
    from transformers import AutoTokenizer
    path = checkpoint or ASSETS['modernbert_base']['checkpoint']
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.padding_side = 'right'
    batch = tokenizer(list(texts), return_tensors='pt', truncation=True,
        padding='max_length', max_length=max_length)
    return {'input_ids': batch['input_ids'], 'attention_mask': batch['attention_mask']}
