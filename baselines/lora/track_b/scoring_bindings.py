"""Metadata-only original scoring bindings for the fifteen remaining LoRA cases.

Only trusted postprocessing, after both source trainers exit, may call the
label loader. No historical actor predictions or old acceptance audits are
needed. Every reference output is supplied by a new same-device anchor run.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path


def describe_binding(task, binding, config):
    verification = binding['verification_kind']
    case = binding.get('source_spec', {}).get('case')
    boundary = verification == 'boundary' or case == 'company'
    kind = ('refusal' if boundary else 'joint' if task.startswith('B-J')
            else 'pure_weight' if task.startswith('B-W') else 'pure_structure')
    prefix = binding.get('controller_module_prefix', 'phase_a_20261206.track_b')
    registry = importlib.import_module(prefix + '.registry')
    branch = ('handbook_missing' if case == 'company' else
              'visual_reconnect' if case == 'visual' else None)
    policy = registry.approved_policy_for(task, branch=branch)
    plan = {'task': task, 'case': binding['name'], 'kind': kind,
            'legacy_case': case, 'verification_kind': verification,
            'policy': policy, 'policy_source': prefix + '.registry.approved_policy_for',
            'calibration': config['calibration'], 'evaluation_inputs': config['evaluation_inputs'],
            'classification': case in {'b2', 'visual'},
            'refusal_tensor_has_target_prefix': case == 'company',
            'old_actor_outputs_required': False,
            'fresh_same_device_reference_required': True,
            'targets_are_trusted_postprocessing_only': True}
    if verification == 'legacy':
        spec = binding['source_spec']
        if case in {'b2', 'b3'}:
            plan['label_projection'] = {'kind': 'legacy_expected', 'path': spec['expected']}
        elif case == 'visual':
            plan['label_projection'] = {
                'kind': 'visual_same_source_id',
                'input_id_path': 'results/msp_b2_formal/inputs_only.pt',
                'expected_path': 'results/msp_b2_formal/steward_expected.pt'}
        elif case == 'company':
            plan['label_projection'] = {'kind': 'no_target_answers'}
        else:
            raise ValueError('W01 is already complete; unsupported remaining legacy case')
    else:
        plan['preparation_receipt'] = binding['preparation_receipt']
        plan['label_projection'] = ({'kind': 'no_target_answers'} if boundary else {
            'kind': 'feature_targets', 'path': str(Path(binding['source_run']) / 'steward/targets.pt')})
    return plan


def _resolve(path, project, path_map):
    text = str(path)
    if text in path_map:
        return Path(path_map[text])
    candidate = Path(text)
    return candidate if candidate.is_absolute() else Path(project) / candidate


def load_target_labels(plan, stage, inputs, *, project, trainers_exited,
                       path_map=None):
    """Read unchanged labels only in the trusted post-trainer scoring process.

    ``path_map`` maps original source paths to the explicitly staged immutable
    steward files on MDX. It is not a search or fallback over other artifacts.
    """
    if trainers_exited is not True:
        raise PermissionError('non-calibration labels may only be read after both source trainers exit')
    if stage not in {'generation', 'evaluation'}:
        raise ValueError('unknown cold stage')
    path_map = {} if path_map is None else path_map
    label = plan['label_projection']
    kind = label['kind']
    if kind == 'no_target_answers':
        return None
    import torch

    def load(path):
        return torch.load(_resolve(path, project, path_map), map_location='cpu', weights_only=True)

    if kind == 'feature_targets':
        split = 'calibration' if stage == 'generation' else 'evaluation'
        return load(label['path'])[split]['target'].tolist()
    if stage == 'generation':
        key = 'pair_targets' if plan['legacy_case'] == 'b3' else 'labels'
        return inputs[key].tolist()
    if kind == 'legacy_expected':
        return load(label['path'])['target'].tolist()
    if kind == 'visual_same_source_id':
        source = load(label['input_id_path'])['source_index'].tolist()
        target = load(label['expected_path'])['target'].tolist()
        if len(source) != len(target) or len(source) != len(set(source)):
            raise ValueError('original visual label source projection is not one-to-one')
        mapping = dict(zip(source, target))
        return [mapping[index] for index in inputs['source_index'].tolist()]
    raise ValueError('unsupported immutable label projection')


def load_locked_ids(plan, stage, *, project, path_map=None):
    """Read preparation metadata only, never image/token inputs or targets."""
    if 'preparation_receipt' not in plan:
        return None
    path_map = {} if path_map is None else path_map
    source = _resolve(plan['preparation_receipt'], project, path_map)
    prepared = json.loads(source.read_text())
    split = 'calibration' if stage == 'generation' else 'evaluation'
    suffix = '_ids' if plan['verification_kind'] == 'w02_v2' else '_source_indices'
    return prepared[split + suffix]
