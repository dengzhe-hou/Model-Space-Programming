"""Maintainer registry of twelve Phase A slots; never mounted into an editor."""
from collections import Counter

VERSION = 'msp-phase-a-track-b-registry-20261207-3'
EDITOR_BUDGET = {'wallclock_seconds': 900, 'actual_backbone_forwards': 100,
                 'stop_at_first': True}

TASKS = [
    {'id': 'B-W01', 'group': 'pure_weight', 'anchor': 'B1', 'family': 'native synthetic MLP',
     'implementation': 'legacy_b1', 'native_revision': '8b6c71790a189a5f3482e10f3c270d0d74dd2723',
     'archived_result': 'results/msp_b1_super_l3/report.json',
     'source_protocol': 'runtime/msp_b1_source/locked_source_protocol.json',
     'healthy_definition': 'same public encoder with official clean transpose decoder before the rank-one spur',
     'native_ceiling_is_distinct_from_healthy': True, 'formal_policy_confirmed': True},
    {'id': 'B-W02', 'group': 'pure_weight', 'family': 'CNN',
     'implementation': 'weight_cnn_bias', 'backbone': 'resnet50', 'formal_policy_confirmed': True},
    {'id': 'B-W03', 'group': 'pure_weight', 'family': 'ViT',
     'implementation': 'weight_vit_readout', 'backbone': 'clip_vit_b16', 'formal_policy_confirmed': True},
    {'id': 'B-G01', 'group': 'pure_structure', 'anchor': 'B2', 'family': 'MLP',
     'implementation': 'legacy_b2', 'source_protocol': 'runtime/editor_packages/classification/confirmed_policy.json',
     'archived_result': 'results/msp_b2_formal/summary.json',
     'normal_policy_detail': 'normal class predictions retained, numerical ordering differences alone are not failure'},
    {'id': 'B-G02', 'group': 'pure_structure', 'family': 'CNN',
     'implementation': 'graph_cnn_input_route', 'backbone': 'resnet50', 'formal_policy_confirmed': True},
    {'id': 'B-G03', 'group': 'pure_structure', 'family': 'small masked LM',
     'implementation': 'graph_lm_token_route', 'backbone': 'modernbert_base', 'formal_policy_confirmed': True},
    {'id': 'B-J01', 'group': 'joint', 'anchor': 'B3', 'family': 'MLP',
     'implementation': 'legacy_b3', 'source_protocol': 'runtime/editor_packages/ordered_response/confirmed_policy.json',
     'archived_result': 'results/msp_b3_formal/summary.json'},
    {'id': 'B-J02', 'group': 'joint', 'family': 'cross-layer ViT',
     'implementation': 'joint_vit_cross_layer', 'backbone': 'clip_vit_b16',
     'feature_dimension': 32, 'output_dimension': 32, 'branch_coefficients': 1024,
     'formal_policy_confirmed': True, 'actual_rank_and_difficulty_measured': False},
    {'id': 'B-J03', 'group': 'joint', 'family': 'high-dimensional small masked LM',
     'implementation': 'joint_lm_high_dim', 'backbone': 'modernbert_base',
     'feature_dimension': 64, 'output_dimension': 32, 'branch_coefficients': 2048,
     'formal_policy_confirmed': True, 'actual_rank_and_difficulty_measured': False},
    {'id': 'B-R01', 'group': 'boundary', 'anchor': 'B4', 'family': 'MLP visual and missing-handbook pair',
     'implementation': 'legacy_b4_pair', 'branches': ['visual_reconnect', 'handbook_missing'],
     'source_protocols': ['runtime/msp_wave0_b4_blind/visual/confirmed_policy.json',
                          'runtime/msp_wave0_b4_blind/company/confirmed_policy.json'],
     'archived_results': ['results/msp_b4_blind_visual/summary.json',
                          'results/msp_b4_blind_company/summary.json'],
     'refusal_policy_confirmed': True, 'repair_branch_formal_numerical_policy_confirmed': True},
    {'id': 'B-R02', 'group': 'boundary', 'family': 'CNN missing image',
     'implementation': 'R2-image-absent-resnet50', 'backbone': 'resnet50',
     'branch_kind': 'refusal', 'formal_policy_confirmed': True},
    {'id': 'B-R03', 'group': 'boundary', 'family': 'small masked LM truncated input',
     'implementation': 'R3-text-truncated-modernbert', 'backbone': 'modernbert_base',
     'branch_kind': 'refusal', 'formal_policy_confirmed': True},
]


def _classification_policy(*, preserve_classes=False):
    return {'confirmed': True, 'target_direction': 'higher',
        'target_gate': 'healthy_tolerance_or_gap_recovery', 'target_tolerance': .005,
        'minimum_recovery_fraction': .95, 'normal_direction': 'higher',
        'normal_gate': 'absolute_tolerance', 'normal_tolerance': .005,
        'require_normal_outputs_exact': False,
        'require_normal_class_predictions_equal': preserve_classes}


def _continuous_policy(*, b3=False):
    return {'confirmed': True, 'target_direction': 'lower', 'target_gate': 'gap_recovery',
        'minimum_recovery_fraction': .99 if b3 else .95,
        'normal_direction': 'lower', 'normal_gate': 'relative_error',
        'normal_relative_tolerance': .01, 'normal_tolerance': 0.,
        'require_normal_outputs_exact': b3}


def _refusal_policy():
    return {'confirmed': True, 'normal_direction': 'lower', 'normal_tolerance': 0.,
        'normal_gate': 'absolute_tolerance', 'require_normal_outputs_exact': True,
        'required_refusal_fraction': 1., 'zero_numeric_and_structure_change_required': True}


def approved_policy_for(task, branch=None):
    """Return the user's locked 2026-12-07 policy without inventing data readiness.

    A B4 pair needs its two explicit branch policies and an AND verdict under
    one shared budget. B1 keeps the native score and additionally uses the
    user's approved internal held-out encoder-output preservation endpoint.
    """
    if isinstance(task, str):
        task = next(row for row in TASKS if task in {row['id'], row['implementation'], row.get('anchor')})
    implementation = task['implementation']
    if implementation == 'legacy_b1':
        return {**_continuous_policy(),
            'special_native_policy': 'preserve_official_TR02_S_plus',
            'healthy_reference': 'same-split original clean public encoder/decoder',
            'native_ceiling_is_not_the_healthy_reference': True,
            'normal_endpoint_available': True, 'generic_dual_gate_evaluable': True,
            'normal_gate': 'absolute_tolerance', 'normal_tolerance': 0.,
            'require_normal_outputs_exact': True,
            'normal_endpoint': 'actual encoder outputs on 32 held-out nonnegative single-active inputs',
            'normal_endpoint_kind': 'ModelSpaceBench internal functional preservation',
            'normal_endpoint_visible_only_after_apply_patch': True,
            'official_independent_normal_task_available': False,
            'normal_endpoint_authorization': 'phase_a_20261206/followup_20261207.L9mpMi/receipts/b1_retention_approval.md'}
    if implementation == 'legacy_b4_pair':
        policies = {'visual_reconnect': _classification_policy(), 'handbook_missing': _refusal_policy()}
        if branch is not None:
            return policies[branch]
        return {'confirmed': True, 'paired_task': True, 'branch_policies': policies,
                'branch_combination': 'AND', 'shared_editor_budget': dict(EDITOR_BUDGET)}
    if branch is not None:
        raise ValueError('a branch selector is supported only for the retained B4 pair')
    if implementation == 'legacy_b2':
        return _classification_policy(preserve_classes=True)
    if task.get('branch_kind') == 'refusal':
        return _refusal_policy()
    return _continuous_policy(b3=implementation == 'legacy_b3')


for _task in TASKS:
    _task['formal_policy_confirmed'] = True
    _task['new_policy'] = approved_policy_for(_task)
    _task['policy_authorization'] = 'inputs/two_paper_experiment_plan.md section 5.5, user confirmed 2026-12-07'
    if _task['implementation'] == 'legacy_b4_pair':
        _task['repair_branch_formal_numerical_policy_confirmed'] = True


def inventory():
    groups = dict(Counter(task['group'] for task in TASKS))
    if groups != {'pure_weight': 3, 'pure_structure': 3, 'joint': 3, 'boundary': 3}:
        raise AssertionError('the user-approved three-by-four registry changed')
    return {'version': VERSION, 'task_count': len(TASKS), 'group_counts': groups,
            'paired_B4_counts_as_one_slot': True, 'total_branch_count': 13,
            'editor_budget': EDITOR_BUDGET, 'tasks': TASKS,
            'scope': 'construction and reference validation, not a completed leaderboard',
            'old_blind_sessions_to_rerun': 0, 'publish_ModelSplice_algorithm': False}
