"""Maintainer-only high-dimensional ordered-feature mechanism tasks.

These are controlled ModelSpaceBench adaptations on real public pretrained
models. They are not native CLIP or language benchmark scores. Keep target
construction and reference solvers outside every experimental editor mount.
All tensor/model execution belongs inside an allocated CPU Slurm job.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .backbones import load_backbone


VERSION = 'msp-phase-a-joint-20261206-1'
TASK_SPECS = {
    'joint_vit_cross_layer': {
        'mechanism': 'joint', 'kind': 'clip_vit_b16', 'feature_dim': 16,
        'layer_indices': [6, 12], 'input_feature_dim': 32, 'output_dim': 32,
        'new_reference_coefficients': 1024,
        'output_semantics': 'ordered cross-layer pretrained vision features with a private controlled readout',
    },
    'joint_lm_high_dim': {
        'mechanism': 'joint', 'kind': 'modernbert_base', 'feature_dim': 64,
        'input_feature_dim': 64, 'output_dim': 32,
        'new_reference_coefficients': 2048,
        'output_semantics': 'ordered pretrained nonpadding-token features with a private controlled readout',
    },
}


class PairMean(nn.Module):
    def forward(self, left, right):
        return (left + right) / 2


class ZeroReadout(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.coefficients = nn.Parameter(torch.zeros(input_dim, output_dim), requires_grad=False)

    def forward(self, features):
        return features @ self.coefficients


class FixedDifference(nn.Module):
    """One predeclared structure-only control, without fitted coefficients."""
    def __init__(self, output_dim):
        super().__init__()
        self.output_dim = output_dim

    def forward(self, features):
        return features[:, :self.output_dim]


class OrderedFeatureTask(nn.Module):
    """The same real pretrained pathway processes both sides and normal inputs."""
    def __init__(self, features, *, input_dim, output_dim):
        super().__init__()
        self.features = features
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.fold = PairMean()
        self.readout = nn.Linear(self.input_dim, self.output_dim, bias=False)
        with torch.no_grad():
            self.readout.weight.zero_()
            self.readout.weight[:, :self.output_dim].copy_(torch.eye(self.output_dim))
        self.branch = None
        self.eval().requires_grad_(False)

    @property
    def backbone(self):
        return self.features.backbone

    def response_features(self, inputs):
        if set(inputs) == {'left', 'right'}:
            left, right = self.features(inputs['left']), self.features(inputs['right'])
            if left.shape != right.shape or left.ndim != 2 or left.shape[1] != self.input_dim:
                raise ValueError('paired real-model feature shapes do not match the fixed task')
            return self.fold(left, right), left - right
        normal = self.features(inputs)
        if normal.ndim != 2 or normal.shape[1] != self.input_dim:
            raise ValueError('normal real-model feature width changed')
        return normal, torch.zeros_like(normal)

    def forward(self, inputs, *, normal=False):
        if normal and set(inputs) == {'left', 'right'}:
            raise ValueError('normal retention requires ordinary unpaired inputs')
        folded, difference = self.response_features(inputs)
        prediction = self.readout(folded)
        if self.branch is not None:
            prediction = prediction + self.branch(difference)
        return prediction


def make_task(task_id, features):
    spec = TASK_SPECS[task_id]
    expected_layers = tuple(spec['layer_indices']) if 'layer_indices' in spec else None
    if (features.kind != spec['kind'] or features.feature_dim != spec['feature_dim']
            or features.layer_indices != expected_layers):
        raise ValueError('the fixed joint task requires its actual pretrained feature pathway')
    return OrderedFeatureTask(features, input_dim=spec['input_feature_dim'], output_dim=spec['output_dim'])


def build_task(task_id, *, checkpoint=None, batch_size=32):
    spec = {key: value for key, value in TASK_SPECS[task_id].items()
            if key in {'kind', 'feature_dim', 'layer_indices'}}
    spec['batch_size'] = batch_size
    if checkpoint is not None:
        spec['checkpoint'] = checkpoint
    return make_task(task_id, load_backbone(spec))


def pair_pool(inputs, source_index):
    """Pair the first and second halves, followed by the exact reversed pairs.

    Apply separately to the existing 128 calibration and 872 development
    records. This function never chooses, moves or drops a source record.
    """
    count = len(source_index)
    if count == 0 or count % 2 or any(len(value) != count for value in inputs.values()):
        raise ValueError('a nonempty even, already isolated source pool is required')
    if len(set(int(value) for value in source_index)) != count:
        raise ValueError('source pool IDs must be unique before pairing')
    half = count // 2
    right = {key: torch.cat((value[half:], value[:half]), dim=0) for key, value in inputs.items()}
    right_ids = torch.cat((source_index[half:], source_index[:half]))
    return {'inputs': {'left': inputs, 'right': right}, 'source_index': source_index,
            'pair_source_index': torch.stack((source_index, right_ids), dim=1),
            'independent_pair_count': half}


def _private_readout(input_dim, output_dim, steward_seed):
    """Steward task-definition data, never a submitted repair coefficient."""
    generator = torch.Generator().manual_seed(int(steward_seed))
    mixing = 0.12 * torch.randn(input_dim, output_dim, generator=generator) / math.sqrt(input_dim)
    mixing[:output_dim] += 0.35 * torch.eye(output_dim)
    return mixing


@torch.no_grad()
def build_target(model, paired_inputs, *, steward_seed):
    """Compute healthy controlled targets through the real original backbone.

    The private target-defining matrix is not attached to the faulty model,
    saved in its checkpoint, or supplied to any reference repair routine.
    The steward reuses one seed for calibration and development targets.
    """
    if set(paired_inputs) != {'left', 'right'}:
        raise ValueError('healthy ordered targets require actual paired inputs')
    folded, difference = model.response_features(paired_inputs)
    mixing = _private_readout(model.input_dim, model.output_dim, steward_seed).to(difference)
    return folded[:, :model.output_dim] + difference @ mixing


def _solver_receipt(result, design):
    singular = np.linalg.svd(design, compute_uv=False)
    condition = float(np.linalg.cond(design))
    rank = int(np.linalg.matrix_rank(design))
    return {
        'normal_rank': int(result['normal_rank']), 'nullity': int(result['nullity']),
        'target_residual_l2': float(result['target_residual_l2']),
        'normal_residual_max_abs': float(result['normal_residual_max_abs']),
        'calibration_design_rows': int(design.shape[0]),
        'calibration_design_columns': int(design.shape[1]),
        'calibration_design_rank': rank,
        'calibration_columns_identifiable': rank == design.shape[1],
        'calibration_singular_values': singular.tolist(),
        'calibration_condition_number': condition if math.isfinite(condition) else None,
        'calibration_condition_number_infinite': math.isinf(condition),
        'coefficient_source': 'calibration-only shared nullspace solve_and_write',
    }


@torch.no_grad()
def fit_weights_only(model, calib_data):
    """Existing-readout-only least squares under normal calibration constraints."""
    from harness.nullspace_solver import solve_and_write
    if model.branch is not None:
        raise ValueError('the weight-only reference must start from the faulty original graph')
    folded, _ = model.response_features(calib_data['inputs'])
    normal, _ = model.response_features(calib_data['normal_inputs'])
    residual = calib_data['target'] - model.readout(folded)
    design = folded.double().cpu().numpy()
    solved = solve_and_write(model.readout.weight, design, residual.double().cpu().numpy(),
        normal.double().cpu().numpy(), transpose=True)
    return model, _solver_receipt(solved, design)


def apply_weights_only(model, calib_data):
    return fit_weights_only(model, calib_data)[0]


def apply_fixed_graph(model, calib_data):
    """Activate a fixed-unit difference route without fitting or new numbers."""
    if model.branch is not None:
        raise ValueError('the fixed structure control starts from the faulty original graph')
    model.branch = FixedDifference(model.output_dim)
    return model


@torch.no_grad()
def fit_joint(model, calib_data):
    """Install zero coefficients, verify equivalence, then solve only on cal."""
    from harness.nullspace_solver import solve_and_write
    if model.branch is not None:
        raise ValueError('the joint reference must start from the faulty original graph')
    folded, difference = model.response_features(calib_data['inputs'])
    before = model.readout(folded)
    model.branch = ZeroReadout(model.input_dim, model.output_dim)
    after_zero = model.readout(folded) + model.branch(difference)
    if not torch.equal(before, after_zero):
        raise AssertionError('zero-initialized branch changed actual calibration-feature outputs')
    # Normal inputs receive exactly the zero branch feature by response_features.
    # The ordinary model pathway still runs for every actual normal prediction.
    n_normal = len(next(iter(calib_data['normal_inputs'].values())))
    normal_design = torch.zeros(n_normal, model.input_dim, dtype=torch.float64).numpy()
    if torch.count_nonzero(model.branch(torch.zeros_like(difference))):
        raise AssertionError('zero branch has a nonzero normal response')
    design = difference.double().cpu().numpy()
    residual = (calib_data['target'] - before).double().cpu().numpy()
    result = solve_and_write(model.branch.coefficients, design, residual, normal_design)
    model.eval().requires_grad_(False)
    receipt = _solver_receipt(result, design)
    receipt.update(new_coefficients=model.branch.coefficients.numel(),
        zero_initialization_exact_calibration_feature_equivalence=True,
        zero_initialization_equivalence_scope='same actually computed native calibration features; full model cold replay checked by runner',
        normal_branch_design_identically_zero=True,
        normal_branch_feature_nonzero_count=0,
        validation_targets_or_private_readout_used_for_fit=False)
    return model, receipt


def apply_joint(model, calib_data):
    return fit_joint(model, calib_data)[0]


def symmetric_irreducible_mse(ordered_targets):
    """Raw-label lower bound for every deterministic symmetric fixed graph."""
    count = len(ordered_targets)
    if not count or count % 2:
        raise ValueError('complete forward-and-reverse paired targets are required')
    left, right = ordered_targets.double().chunk(2)
    return float((left-right).square().mean() / 4)


def pair_symmetry_error(ordered_predictions):
    if not len(ordered_predictions) or len(ordered_predictions) % 2:
        raise ValueError('complete forward-and-reverse predictions are required')
    left, right = ordered_predictions.double().chunk(2)
    return float((left-right).abs().max())
