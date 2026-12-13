"""Fresh trusted normal/fault/healthy measurements after both LoRA trainers exit.

Never reads historical predictions. Original labels remain in this host-side
scorer and are never mounted into either calibration-only training process.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import socket
import sys
import time
import types

from scoring_bindings import describe_binding, load_target_labels, load_locked_ids


def _write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def _load_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@contextmanager
def _adapter_context(config):
    source = Path(config['model_source'])
    names = {path.stem for path in source.glob('*.py')} | {'trusted_lora_anchor_adapter', 'native_w02_adapter'}
    old_path = list(sys.path)
    previous = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path.insert(0, str(source))
    try:
        # W02's existing trusted wrapper imports this exact runtime file alias.
        for original, destination in config.get('runtime_mounts', []):
            if str(destination).endswith('/native_w02_adapter.py'):
                _load_module('native_w02_adapter', original)
        yield _load_module('trusted_lora_anchor_adapter', config['adapter_source'])
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(previous)
        sys.path[:] = old_path


def _move(value, device):
    import torch
    if isinstance(value, torch.Tensor):
        return value.to(device=device)
    if isinstance(value, dict):
        return {key: _move(item, device) for key, item in value.items()}
    return value


def _device_runtime(model, device):
    """Move native tensors, without changing precision or any mathematical op."""
    import torch
    model.to(device=device)
    features = getattr(model, 'features', None)
    if isinstance(features, torch.nn.Module) and hasattr(features, 'prepare_inputs'):
        original = features.prepare_inputs

        def prepare(_self, inputs):
            return _move(original(inputs), device)

        features.prepare_inputs = types.MethodType(prepare, features)
    return model


def _legacy_healthy(case, model, data, native_normal):
    import torch
    if case in {'b2', 'visual'}:
        return native_normal
    if case != 'b3':
        return None
    source = data['normal_source_index'].tolist()
    lookup = {int(index): position for position, index in enumerate(source)}
    if len(lookup) != len(source):
        raise ValueError('existing normal source IDs must remain unique')
    pairs = data['pair_source_index'].tolist()
    positions = torch.tensor([[lookup[int(left)], lookup[int(right)]] for left, right in pairs],
                             dtype=torch.long, device=native_normal.device)
    images = data['normal_images']
    if not torch.equal(images[positions], data['pair_images']):
        raise ValueError('frozen J01 pair IDs and actual images differ')
    generator = torch.Generator(device='cpu').manual_seed(20261206+131071)
    mixing = (torch.eye(10, dtype=torch.float32)*.32
              + torch.randn(10, 10, generator=generator, dtype=torch.float32)*.075).to(native_normal)
    first, second = native_normal[positions[:, 0]], native_normal[positions[:, 1]]
    return (first+second)/2 + (first-second) @ mixing


def _generic_healthy(task, plan, model, data, config, binding):
    import torch
    if plan['kind'] == 'refusal':
        return None, model(data['normal_inputs'])
    if task == 'B-W02':
        path = config.get('clean_public_checkpoint')
        path = Path(path) if path else Path(config['checkpoint'])/'pretrained/weights.pth'
        state = torch.load(path, map_location='cpu', weights_only=True)
        model.features.backbone.fc.bias.copy_(state['fc.bias'].to(model.features.backbone.fc.bias))
        del state
        return model(data['inputs']), model(data['normal_inputs'], normal=True)
    if task in {'B-W03', 'B-W04'}:
        weight = model.readout.weight
        weight.copy_(torch.eye(weight.shape[0], weight.shape[1], dtype=weight.dtype, device=weight.device))
        return model(data['inputs']), model(data['normal_inputs'], normal=True)
    if task in {'B-G02', 'B-G03', 'B-G04'}:
        model.path_connected = True
        return model(data['inputs']), model(data['normal_inputs'], normal=True)
    if task in {'B-J02', 'B-J03', 'B-J04'}:
        summary_path = config.get('source_summary') or str(Path(binding['source_run'])/'summary.json')
        summary = json.loads(Path(summary_path).read_text())
        steward_seed = summary['seed']
        folded, difference = model.response_features(data['inputs'])
        generator = torch.Generator(device='cpu').manual_seed(int(steward_seed))
        mixing = .12*torch.randn(model.input_dim, model.output_dim, generator=generator) / model.input_dim**.5
        mixing[:model.output_dim] += .35*torch.eye(model.output_dim)
        target = folded[:, :model.output_dim] + difference @ mixing.to(difference)
        return target, model(data['normal_inputs'], normal=True)
    raise ValueError('no original healthy construction for this fixed task')


def _target_count(plan, data):
    legacy = plan['legacy_case']
    if legacy == 'b3':
        return len(data['pair_images'])
    if legacy in {'visual', 'company'}:
        return len(data['questions'])
    if plan['kind'] == 'refusal':
        return 0
    return len(data['source_index'])


def build_anchor_bundles(task, binding, config, audits, device, output):
    """Execute fresh exact-checkpoint anchors in the current granted allocation.

    ``config['trainers_exited']`` must be true. ``config['project']`` and the
    optional exact ``trusted_path_map`` resolve staged immutable label files.
    The caller certifies its systemd/Slurm hard limits before this function.
    """
    if config.get('trainers_exited') is not True or set(audits) != {'generation', 'evaluation'}:
        raise PermissionError('both independent source trainers must exit before trusted label/anchor work')
    import torch
    from harness.audit_zero_grad import ZeroGradientAudit
    torch.set_num_threads(1)
    if device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    project = config['project']
    plan = config.get('scoring_plan') or describe_binding(task, binding, config)
    bundles = {}
    with _adapter_context(config) as adapter:
        for stage in ('generation', 'evaluation'):
            started = time.monotonic()
            candidate_device = audits[stage].get('device')
            if not isinstance(candidate_device, dict):
                raise ValueError('actual candidate tensor device receipt must be recorded before anchor comparison')
            candidate_parameters = candidate_device.get('actual_parameter_devices')
            if (not isinstance(candidate_parameters, list) or not candidate_parameters
                    or any(not isinstance(item, str) for item in candidate_parameters)):
                raise ValueError('actual candidate parameter devices are missing')
            model = _device_runtime(adapter.load_original(config['checkpoint']), device).eval().requires_grad_(False)
            anchor_parameters = sorted({str(parameter.device) for parameter in model.parameters()})
            data = (adapter.load_calibration(config['calibration']) if stage == 'generation'
                    else adapter.load_evaluation_inputs(config['evaluation_inputs']))
            locked_ids = load_locked_ids(plan,stage,project=project,
                                         path_map=config.get('trusted_path_map'))
            if locked_ids is not None and data['source_index'].tolist() != locked_ids:
                raise ValueError('actual input IDs differ from original locked preparation metadata')
            target_truth = load_target_labels(plan, stage, data, project=project,
                trainers_exited=True, path_map=config.get('trusted_path_map'))
            data = _move(data, device)
            n = _target_count(plan, data)
            backbone = adapter.backbone(model)
            with ZeroGradientAudit(model, backbone, stage='evaluation', include_buffers=True) as audit:
                with torch.no_grad():
                    fault = adapter.predict(model, data)
                    if plan['legacy_case'] is not None:
                        normal = fault[n:]
                        healthy = _legacy_healthy(plan['legacy_case'], model, data, normal)
                    else:
                        healthy, normal = _generic_healthy(task, plan, model, data, config, binding)
            if audit.receipt['runtime_pass'] is not True:
                raise RuntimeError('fresh original anchor failed actual zero-gradient audit')
            identifiers = adapter.identifiers(data)
            candidate_ids = audits[stage].get('identifiers', audits[stage].get('evaluation_ids'))
            if identifiers != candidate_ids:
                raise ValueError('fresh anchor source IDs differ from source-replayed model')
            questions = data.get('question_inputs', data.get('questions', []))
            receipt = {'same_device_as_candidate': True,
                'candidate_device_receipt': candidate_device, 'anchor_requested_device': str(device),
                'anchor_parameter_devices': anchor_parameters,
                'same_original_checkpoint': True, 'original_checkpoint': config['checkpoint'],
                'computed_after_trainers_exited': True, 'candidate_mounted': False,
                'host': socket.gethostname(), 'stage': stage,
                'source_constructed_healthy_reference': True,
                'historical_prediction_files_read': False,
                'actual_backbone_forwards': audit.forward_calls, 'zero_gradient_audit': audit.receipt,
                'elapsed_seconds': time.monotonic()-started}
            receipt['same_device_as_candidate'] = sorted(candidate_parameters) == anchor_parameters
            bundle = {'identifiers': identifiers, 'target_count': n,
                'normal_reference': normal.detach().cpu().tolist(), 'target_truth': target_truth,
                'fault_target': fault[:n].detach().cpu().tolist() if plan['kind'] != 'refusal' else None,
                'healthy_target': healthy.detach().cpu().tolist() if healthy is not None else None,
                'anchor_receipt': receipt, 'question_count': len(questions),
                'question_inputs': questions}
            _write(output/(stage+'_fresh_anchor.json'), bundle)
            bundles[stage] = bundle
            del model, data, fault, normal, healthy
    return bundles
