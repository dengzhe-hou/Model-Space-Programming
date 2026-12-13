"""Maintainer-only extra pure-weight and pure-graph controlled tasks.

The original public pretrained backbone executes on every prediction. Task
builders, damage seed and reference solvers must not enter editor packages.
The fixed graph control for a weight task is an output-preserving module
wrapper. It is a specified failing control, not a proof about every possible
architecture modification.
"""
from __future__ import annotations

import torch
from torch import nn

from .backbones import load_backbone

TASK_SPECS = {
    'weight_cnn_bias': {'mechanism': 'weight', 'kind': 'resnet50', 'feature_dim': 64,
        'output_semantics': 'original ImageNet-head logits on adapted true MNIST images'},
    'weight_vit_readout': {'mechanism': 'weight', 'kind': 'clip_vit_b16', 'feature_dim': 16,
        'output_semantics': 'controlled 16-dimensional original vision feature readout'},
    'graph_cnn_input_route': {'mechanism': 'graph', 'kind': 'resnet50', 'feature_dim': 64,
        'output_semantics': '64-dimensional original CNN avgpool features'},
    'graph_lm_token_route': {'mechanism': 'graph', 'kind': 'modernbert_base', 'feature_dim': 64,
        'output_semantics': '64-dimensional original final nonpadding-token features'},
}


class NativeClassifierBias(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.features = features
        self.eval().requires_grad_(False)

    @property
    def backbone(self):
        return self.features.backbone

    def forward(self, inputs, *, normal=False):
        # Real original ResNet classifier, including all original head weights.
        images = inputs['images']
        return torch.cat([self.backbone(self.features.prepare_inputs(
            {'images': images[start:start+self.features.batch_size]}))
            for start in range(0, len(images), self.features.batch_size)], dim=0)


class FeatureReadout(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.features = features
        d = features.feature_dim
        self.readout = nn.Linear(d, d, bias=False)
        with torch.no_grad():
            self.readout.weight.copy_(torch.eye(d))
        self.eval().requires_grad_(False)

    @property
    def backbone(self):
        return self.features.backbone

    def forward(self, inputs, *, normal=False):
        hidden = self.features(inputs)
        return hidden if normal else self.readout(hidden)


class RoutedFeatures(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.features = features
        self.path_connected = True
        self.readout_bias = nn.Parameter(torch.zeros(features.feature_dim), requires_grad=False)
        self.eval().requires_grad_(False)

    @property
    def backbone(self):
        return self.features.backbone

    def forward(self, inputs, *, normal=False):
        if normal or self.path_connected:
            values = inputs
        elif self.features.kind == 'modernbert_base':
            # Both token content and its original length mask are disconnected.
            # Fixed-length padding from fixed_text_inputs ensures no mask/length
            # side channel to the original content remains in this fault.
            values = {'input_ids': torch.full_like(inputs['input_ids'], 50281),
                      'attention_mask': torch.ones_like(inputs['attention_mask'])}
        else:
            values = {'images': torch.zeros_like(inputs['images'])}
        hidden = self.features(values)
        return hidden if normal else hidden + self.readout_bias


class PreservingWrapper(nn.Module):
    """One explicit fixed structural control for an already valid graph."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    @property
    def backbone(self):
        return self.model.backbone

    def forward(self, inputs, *, normal=False):
        return self.model(inputs, normal=normal)


def make_task(task_id, features, *, seed=20261206, damaged=True):
    """Construct one task from a separately loaded, unshared original backbone."""
    expected = TASK_SPECS[task_id]
    if features.kind != expected['kind'] or features.feature_dim != expected['feature_dim']:
        raise ValueError('pretrained kind or feature width does not match this fixed task')
    generator = torch.Generator().manual_seed(seed)
    if task_id == 'weight_cnn_bias':
        model = NativeClassifierBias(features)
        if damaged:
            with torch.no_grad():
                model.backbone.fc.bias.add_(2.0 * torch.randn(model.backbone.fc.bias.shape, generator=generator))
    elif task_id == 'weight_vit_readout':
        model = FeatureReadout(features)
        if damaged:
            with torch.no_grad():
                model.readout.weight.add_(0.25 * torch.randn(model.readout.weight.shape, generator=generator))
    else:
        model = RoutedFeatures(features)
        model.path_connected = not damaged
    model.eval().requires_grad_(False)
    return model


def build_task(task_id, *, seed=20261206, damaged=True, checkpoint=None):
    spec = {key: value for key, value in TASK_SPECS[task_id].items() if key in {'kind', 'feature_dim'}}
    if checkpoint is not None:
        spec['checkpoint'] = checkpoint
    return make_task(task_id, load_backbone(spec), seed=seed, damaged=damaged)


@torch.no_grad()
def apply_weight_reference(model, calib_data):
    """Derive all coefficients from current calibration inputs and targets."""
    inputs, target = calib_data['inputs'], calib_data['target']
    if isinstance(model, NativeClassifierBias):
        prediction = model(inputs)
        correction = (target.double() - prediction.double()).mean(dim=0)
        model.backbone.fc.bias.add_(correction.to(model.backbone.fc.bias))
    elif isinstance(model, FeatureReadout):
        x = model.features(inputs).double()
        fit = torch.linalg.lstsq(x, target.double(), driver='gelsd')
        model.readout.weight.copy_(fit.solution.T.to(model.readout.weight))
    elif isinstance(model, RoutedFeatures):
        prediction = model(inputs)
        correction = (target.double() - prediction.double()).mean(dim=0)
        model.readout_bias.add_(correction.to(model.readout_bias))
    else:
        raise TypeError('unsupported fixed weight reference')
    return model


def apply_graph_reference(model, calib_data):
    if isinstance(model, RoutedFeatures):
        model.path_connected = True
        return model
    if isinstance(model, (NativeClassifierBias, FeatureReadout)):
        return PreservingWrapper(model)
    raise TypeError('unsupported fixed graph reference')


def fixed_graph_weight_obstruction(task_id):
    if TASK_SPECS[task_id]['mechanism'] != 'graph':
        return None
    return ('The entire actual image or both token content and its attention mask '
            'are replaced by one fixed input. Every deterministic fixed-graph '
            'parameter assignment therefore gives the same output for all '
            'same-shaped inputs. Real healthy output variation and the optimal '
            'constant calibration fit must be recorded in the actual run.')
