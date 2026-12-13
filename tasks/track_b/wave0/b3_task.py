"""Controlled ordered-response task on the pinned, frozen MNIST MLP.

This is a nonblind task-development adapter, not a native upstream benchmark
problem. Repair coefficients are computed from calibration observations only.
"""

from __future__ import annotations

import torch
from torch import nn

from model_adapter import normalize
from nullspace_solver import solve_nullspace
from probe_tools import ZeroInitLinearBranch, paired_layer_probe


VERSION = "track-b-b3-task-20261206-v2-audited-driver"


class PairMean(nn.Module):
    def forward(self, logits):
        return (logits[:, 0] + logits[:, 1]) / 2


class OrderedPairTask(nn.Module):
    """Single images retain the original classifier, ordered pairs are folded.

    The controlled task's initial readout is identity. The healthy target for
    an ordered pair is the original pretrained response to its first image.
    """

    def __init__(self, backbone: nn.Module, output_dim: int = 10):
        super().__init__()
        self.backbone = backbone
        self.output_dim = output_dim
        self.fold = PairMean()
        self.readout = nn.Linear(output_dim, output_dim)
        with torch.no_grad():
            nn.init.eye_(self.readout.weight)
            self.readout.bias.zero_()
        self.branch = None
        self.requires_grad_(False)
        self.eval()

    def features(self, images):
        if images.ndim == 3:
            logits = self.backbone(normalize(images))
            return logits, torch.zeros_like(logits)
        if images.ndim != 4 or images.shape[1:] != (2, 28, 28):
            raise ValueError("expected grayscale images or ordered pairs of images")
        logits = self.backbone(normalize(images.flatten(0, 1)))
        logits = logits.reshape(images.shape[0], 2, self.output_dim)
        return self.fold(logits), logits[:, 0] - logits[:, 1]

    def forward(self, images):
        folded, difference = self.features(images)
        result = self.readout(folded)
        if self.branch is not None:
            result = result + self.branch(difference)
        return result


def _augmented(features):
    return torch.cat((features, torch.ones_like(features[:, :1])), dim=1)


def fit_weights_only(model: OrderedPairTask, calib_data: dict):
    """Existing-readout-only control under the normal-output constraint."""
    if model.branch is not None:
        raise ValueError("weight-only control starts without a structural branch")
    with torch.no_grad():
        target_features, _ = model.features(calib_data["pair_images"])
        normal_features, _ = model.features(calib_data["normal_images"])
        residual = calib_data["pair_targets"] - model.readout(target_features)
    result = solve_nullspace(
        _augmented(target_features).numpy(), residual.numpy(),
        _augmented(normal_features).numpy(),
    )
    delta = torch.as_tensor(result["delta"], dtype=model.readout.weight.dtype)
    with torch.no_grad():
        model.readout.weight.add_(delta[:-1].T)
        model.readout.bias.add_(delta[-1])
    return model, result


def fixed_graph_control(model: OrderedPairTask):
    """Specified fixed-unit readout control, not all possible graph programs."""
    if model.branch is not None:
        raise ValueError("fixed-graph control starts from the original task")
    model.branch = nn.Identity()
    return model


def fit_joint(model: OrderedPairTask, calib_data: dict):
    """Probe, add an exactly zero branch, solve its readout in closed form."""
    if model.branch is not None:
        raise ValueError("joint repair must start from the original task")
    pairs = calib_data["pair_images"]
    with torch.no_grad():
        before_pairs = model(pairs).clone()
        before_normal = model(calib_data["normal_images"]).clone()
    probe = paired_layer_probe(
        model,
        ["backbone.input_layer", "backbone.mid_layer", "fold", "readout"],
        pairs, pairs.flip(1),
    )
    model.branch = ZeroInitLinearBranch(model.output_dim, model.output_dim)
    with torch.no_grad():
        if not torch.equal(before_pairs, model(pairs)):
            raise AssertionError("zero branch changed pair outputs before calibration")
        if not torch.equal(before_normal, model(calib_data["normal_images"])):
            raise AssertionError("zero branch changed normal outputs before calibration")
        _, features = model.features(pairs)
        _, normal_features = model.features(calib_data["normal_images"])
        residual = calib_data["pair_targets"] - before_pairs
    result = solve_nullspace(features.numpy(), residual.numpy(), normal_features.numpy())
    model.branch.assign_solution(result["delta"])
    model.requires_grad_(False)
    return model, {
        "probe": probe,
        "zero_initialization_exact_pair_equal": True,
        "zero_initialization_exact_normal_equal": True,
        "normal_branch_feature_nonzero_count": int(torch.count_nonzero(normal_features)),
        "solver": result,
        "coefficient_source": "calibration-only nullspace_solver.solve_nullspace",
    }


def apply_patch(model, calib_data):
    """Reference nonblind implementation for cold source replay, not an agent run."""
    patched, _ = fit_joint(model, calib_data)
    return patched

