"""Trusted Giant adapter. Candidate receives 32 calibration images and no dev labels."""
from pathlib import Path
import json
import time
import torch
from transformers import AutoModel

_calibration = None
_calibration_labels = None
_original_calibration = None
_prototype_keys = None
_prototypes = None
_device = None
_patched_primary = None
_patched_primary_ids = None


def load_original(checkpoint):
    global _device, _original_calibration, _patched_primary, _patched_primary_ids
    if not torch.cuda.is_available():
        raise RuntimeError('the matching allocated CUDA path is required')
    _device = torch.device('cuda')
    _original_calibration = None
    _patched_primary = None
    _patched_primary_ids = None
    model = AutoModel.from_pretrained(checkpoint,local_files_only=True,use_safetensors=True,
                                      dtype=torch.float32).to(_device).eval()
    model.requires_grad_(False)
    parameter_dtypes = {}
    buffer_dtypes = {}
    for parameter in model.parameters():
        name = str(parameter.dtype)
        parameter_dtypes[name] = parameter_dtypes.get(name,0)+parameter.numel()
    for buffer in model.buffers():
        name = str(buffer.dtype)
        buffer_dtypes[name] = buffer_dtypes.get(name,0)+buffer.numel()
    precision = {'requested_dtype':'torch.float32','actual_parameter_dtype_numel':parameter_dtypes,
        'actual_buffer_dtype_numel':buffer_dtypes,'device':str(_device),
        'all_parameters_frozen':all(not p.requires_grad and p.grad is None for p in model.parameters()),
        'checkpoint_load_is_not_an_inference_score':True}
    Path('/output/model_precision_receipt.json').write_text(json.dumps(precision,indent=2)+'\n')
    if set(parameter_dtypes)!={'torch.float32'}:
        raise ValueError('Giant actual loaded parameter dtypes differ from original float32: '+str(parameter_dtypes))
    if len(model.encoder.layer)!=40 or model.config.hidden_size!=1536:
        raise ValueError('the fixed forty-layer Giant is required')
    if any(not hasattr(layer.mlp,'weights_out') for layer in model.encoder.layer):
        raise ValueError('the original Giant SwiGLU weights_out route is unavailable')
    return model


def load_calibration(path):
    global _calibration, _calibration_labels
    data = torch.load(Path(path),map_location='cpu',weights_only=True)
    if set(data)!={'pixel_values','patch_labels','source_index'} or data['pixel_values'].shape!=(32,3,224,224):
        raise ValueError('unchanged 32-image calibration tensor required')
    if data['patch_labels'].shape!=(32,256) or len(data['source_index'])!=32:
        raise ValueError('calibration patch labels or identifiers differ')
    _calibration_labels = data['patch_labels']
    # The route-only candidate never receives the labels used by the trusted
    # unchanged semantic prototype readout.
    _calibration = {'pixel_values':data['pixel_values'].to(_device),
                    'source_index':list(data['source_index'])}
    return _calibration


def load_evaluation_inputs(path):
    data = torch.load(Path(path),map_location='cpu',weights_only=True)
    if set(data)!={'pixel_values','source_index'} or data['pixel_values'].shape!=(64,3,224,224):
        raise ValueError('input-only complete 64-image development tensor required')
    if len(data['source_index'])!=64 or set(data['source_index']) & set(_calibration['source_index']):
        raise ValueError('development identifiers overlap or have wrong coverage')
    return {'pixel_values':data['pixel_values'].to(_device),'source_index':list(data['source_index'])}


@torch.no_grad()
def _forward_all(model, pixels):
    last, norms, cls, token_counts = [], [], [], []
    before = {}
    def save_prenorm(module,args):
        before['hidden'] = args[0].detach()
    hook = model.layernorm.register_forward_pre_hook(save_prenorm)
    try:
        for images in pixels.split(8):
            before.clear()
            result = model(pixel_values=images)
            hidden = result.last_hidden_state
            if hidden.shape[1] < 257 or hidden.shape[2]!=1536:
                raise ValueError('unexpected Giant native output shape')
            token_counts.extend([int(hidden.shape[1])] * len(images))
            # The appended register is workspace. Keep the original 257 tokens
            # and the exact image order for the existing prototype and scorer.
            last.append(hidden[:,:257].detach().float().cpu())
            norms.append(before['hidden'][:,1:257].float().norm(dim=-1).cpu())
            cls.append(result.pooler_output.detach().float().cpu())
    finally:
        hook.remove()
    return {'last_hidden_state':torch.cat(last),'pre_layernorm_patch_norm':torch.cat(norms),
            'cls':torch.cat(cls),'native_output_token_count':token_counts}


def _build_prototypes(raw):
    global _prototype_keys, _prototypes
    features = torch.nn.functional.normalize(raw['last_hidden_state'][:,1:257],dim=-1)
    sums = torch.zeros((151,1536),dtype=torch.float32)
    counts = torch.zeros(151,dtype=torch.long)
    for feature,norms,labels in zip(features,raw['pre_layernorm_patch_norm'],_calibration_labels):
        valid = (norms<=150)&(labels>0)
        sums.index_add_(0,labels[valid],feature[valid])
        counts.index_add_(0,labels[valid],torch.ones_like(labels[valid]))
    _prototype_keys = counts.nonzero().squeeze(1)
    _prototypes = torch.nn.functional.normalize(sums[_prototype_keys],dim=1)


@torch.no_grad()
def predict(model,data):
    global _original_calibration, _patched_primary, _patched_primary_ids
    # The worker's first original warmup derives the same semantic prototypes
    # from all 32 original calibration images, before candidate import. The
    # first post-generation prediction is retained for complete raw scoring.
    # Contribution checks execute their own full predictions, never cached ones.
    if _original_calibration is None:
        _original_calibration = _forward_all(model,_calibration['pixel_values'])
        _build_prototypes(_original_calibration)
        return _original_calibration['cls'].clone()
    raw = _forward_all(model,data['pixel_values'])
    if _patched_primary is None:
        _patched_primary = raw
        _patched_primary_ids = list(data['source_index'])
    return raw['cls'].clone()


def backbone(model):
    return model.embeddings.patch_embeddings


def identifiers(data):
    return list(data['source_index'])


def architecture(model):
    return {'class':type(model).__name__,'hidden_size':model.config.hidden_size,
        'layers':len(model.encoder.layer),'dtype':str(next(model.parameters()).dtype),
        'named_modules':[[name,type(module).__name__] for name,module in model.named_modules()],
        'embeddings_forward_hook_count':len(model.embeddings._forward_hooks),
        'swiglu_route_hook_count':sum(len(layer.mlp.weights_out._forward_pre_hooks) for layer in model.encoder.layer)}


@torch.no_grad()
def auxiliary_receipt(model,data):
    started = time.perf_counter()
    if _patched_primary is None or _patched_primary_ids!=list(data['source_index']):
        raise ValueError('complete actual post-generation raw predictions were not retained')
    raw = _patched_primary
    features = torch.nn.functional.normalize(raw['last_hidden_state'][:,1:257],dim=-1)
    predictions = torch.stack([_prototype_keys[(feature@_prototypes.T).argmax(dim=1)] for feature in features])
    raw.update(source_index=list(data['source_index']),semantic_predicted_labels=predictions,
               prototype_labels=_prototype_keys,prototype_features=_prototypes)
    torch.save(raw,Path('/output/patched_raw_features.pt'))
    torch.save({**_original_calibration,'source_index':list(_calibration['source_index']),
                'patch_labels':_calibration_labels,'prototype_labels':_prototype_keys,
                'prototype_features':_prototypes},Path('/output/original_calibration_raw_features.pt'))
    routes = []
    for layer_index,layer in enumerate(model.encoder.layer):
        for hook in layer.mlp.weights_out._forward_pre_hooks.values():
            args = getattr(hook,'args',())
            if args and getattr(getattr(hook,'func',None),'__name__','')=='move_activations':
                routes.extend([[layer_index,int(neuron)] for neuron in args[0]])
    original_features = torch.nn.functional.normalize(_original_calibration['last_hidden_state'][:,1:257], dim=-1)
    original_predictions = torch.stack([_prototype_keys[(feature@_prototypes.T).argmax(dim=1)] for feature in original_features])
    return {'dense_predictions':predictions.tolist(),
        'pre_layernorm_patch_norms':raw['pre_layernorm_patch_norm'].tolist(),
        'prototype_labels':_prototype_keys.tolist(),
        'original_calibration_dense_predictions':original_predictions.tolist(),
        'original_calibration_patch_norms':_original_calibration['pre_layernorm_patch_norm'].tolist(),
        'original_initialization_forwards':0,
        'scope':'complete calibration or fixed official input-only feature replay after apply_patch',
        'raw_features_path':'patched_raw_features.pt','trusted_inference_batch_size':8,'original_calibration_features_path':'original_calibration_raw_features.pt',
        'input_count':len(data['source_index']),'original_patch_count_per_image':256,
        'scoring_last_hidden_state_shape':list(raw['last_hidden_state'].shape),
        'native_output_token_counts':raw['native_output_token_count'],
        'output_model_format':'original ModelOutput; scorer keeps CLS plus the original 256 image patches and excludes added workspace tokens',
        'all_parameters_frozen':all(not p.requires_grad and p.grad is None for p in model.parameters()),
        'actual_signed_swiglu_routes':routes,'actual_route_count':len(routes),
        'verification_forwards_also_in_main_audit_total':True,
        'complete_auxiliary_model_forwards':0,
        'raw_features_from_complete_primary_predictions':True,
        'contribution_checks_execute_full_calibration_not_cached_outputs':True,
        'normal_threshold_locked_here':False,'formal_task_pass':None,
        'elapsed_seconds':time.perf_counter()-started}
