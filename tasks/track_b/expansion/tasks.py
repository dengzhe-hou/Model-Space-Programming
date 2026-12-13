"""Maintainer-only fourth slots on existing frozen public lightweight models.

These are controlled ModelSpaceBench tasks, not published dataset task scores.
Only neutral model computation is exported to the isolated candidate process.
"""
from __future__ import annotations

import torch

from phase_a_20261206.track_b.backbones import load_backbone
from phase_a_20261206.track_b.controlled_tasks import (
    FeatureReadout, RoutedFeatures, apply_weight_reference, apply_graph_reference,
)
from phase_a_20261206.track_b.joint_tasks import (
    OrderedFeatureTask, pair_pool, build_target, fit_weights_only,
    apply_fixed_graph, fit_joint, pair_symmetry_error, symmetric_irreducible_mse,
)

VERSION = 'msp-sprint24-b-expansion-20261207-1'
TASK_SPECS = {
    'weight_lm_readout_v4': {
        'slot': 'B-W04', 'mechanism': 'weight', 'kind': 'modernbert_base',
        'feature_dim': 16,
        'output_semantics': 'controlled original 16-dimensional final-token feature readout',
        'source_lineage': 'public ModernBERT-base; controlled feature-readout perturbation',
    },
    'graph_vit_input_route_v4': {
        'slot': 'B-G04', 'mechanism': 'graph', 'kind': 'clip_vit_b16',
        'feature_dim': 64,
        'output_semantics': 'controlled original 64-dimensional CLIP vision pooler features',
        'source_lineage': 'public CLIP ViT-B/16; controlled absent computation route',
    },
    'joint_cnn_ordered_v4': {
        'slot': 'B-J04', 'mechanism': 'joint', 'kind': 'resnet50',
        'feature_dim': 64, 'input_feature_dim': 64, 'output_dim': 32,
        'new_reference_coefficients': 2048,
        'output_semantics': 'ordered actual ResNet avgpool features with controlled readout mismatch',
        'source_lineage': 'public ImageNet ResNet50; controlled ordered-pair feature folding',
    },
}


def make_task(task_id, features, *, seed=20261206, damaged=True):
    spec = TASK_SPECS[task_id]
    if features.kind != spec['kind'] or features.feature_dim != spec['feature_dim']:
        raise ValueError('the fixed task must use its actual original pretrained feature pathway')
    if spec['mechanism'] == 'joint':
        return OrderedFeatureTask(features, input_dim=spec['input_feature_dim'], output_dim=spec['output_dim'])
    if spec['mechanism'] == 'graph':
        model = RoutedFeatures(features)
        model.path_connected = not damaged
    else:
        model = FeatureReadout(features)
        if damaged:
            generator = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                model.readout.weight.add_(.25 * torch.randn(model.readout.weight.shape, generator=generator))
    return model.eval().requires_grad_(False)


def build_task(task_id, *, checkpoint=None, batch_size=32):
    spec = TASK_SPECS[task_id]
    load_spec = {'kind': spec['kind'], 'feature_dim': spec['feature_dim'], 'batch_size': batch_size}
    if checkpoint is not None:
        load_spec['checkpoint'] = checkpoint
    return make_task(task_id, load_backbone(load_spec))


def fixed_graph_weight_obstruction(task_id):
    if TASK_SPECS[task_id]['mechanism'] == 'graph':
        return ('The entire input image is replaced before original vision preprocessing by one fixed '
                'zero image. Every deterministic fixed-graph parameter assignment therefore has identical '
                'responses on equal-shaped source images. Actual healthy variation and best constant '
                'calibration fits are recorded, rather than treating this statement as a measured score.')
    return None
