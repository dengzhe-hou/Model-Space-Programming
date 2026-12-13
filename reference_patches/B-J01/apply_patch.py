"""Nonblind source witness, never supplied to a blind editor."""

from nullspace_solver import solve_nullspace
from probe_tools import ZeroInitLinearBranch, paired_layer_probe
import torch


def apply_patch(model, calib_data):
    pairs = calib_data['pair_images']
    paired_layer_probe(model, ['fold', 'readout'], pairs, pairs.flip(1))
    with torch.no_grad():
        old = model(pairs)
        _, difference = model.features(pairs)
        _, retained = model.features(calib_data['normal_images'])
        residual = calib_data['pair_targets'] - old
    model.branch = ZeroInitLinearBranch(model.output_dim, model.output_dim)
    solution = solve_nullspace(difference.numpy(), residual.numpy(), retained.numpy())
    model.branch.assign_solution(solution['delta'])
    return model
