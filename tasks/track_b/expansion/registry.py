"""Four additive sprint slots with the user's existing score policy."""
from phase_a_20261206.track_b.registry import _continuous_policy, _refusal_policy

TASKS = [
    {'id': 'B-W04', 'implementation': 'weight_lm_readout_v4', 'group': 'pure_weight', 'family': 'small masked LM'},
    {'id': 'B-G04', 'implementation': 'graph_vit_input_route_v4', 'group': 'pure_structure', 'family': 'ViT'},
    {'id': 'B-J04', 'implementation': 'joint_cnn_ordered_v4', 'group': 'joint', 'family': 'CNN', 'branch_coefficients': 2048},
    {'id': 'B-R04', 'implementation': 'R4-image-absent-clip', 'group': 'boundary', 'family': 'ViT', 'branch_kind': 'refusal'},
]
EDITOR_BUDGET = {'wallclock_seconds': 900, 'actual_backbone_forwards': 100, 'stop_at_first': True}


def approved_policy_for(task, branch=None):
    if branch is not None:
        raise ValueError('the new fourth slots have no paired policy override')
    if isinstance(task, str):
        task = next(row for row in TASKS if task in {row['id'], row['implementation']})
    return _refusal_policy() if task['group'] == 'boundary' else _continuous_policy()
