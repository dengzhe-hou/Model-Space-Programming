"""Steward-side controlled routing construction, not an editor-visible builder."""
import torch
from torch import nn
from model_adapter import normalize


class Route(nn.Module):
    def __init__(self):
        super().__init__()
        self.enabled = False

    def forward(self, logits):
        return logits if self.enabled else logits * 0.0


class RoutedClassifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.route = Route()

    def forward(self, images, *, normal=False):
        logits = self.backbone(normalize(images))
        return logits if normal else self.route(logits)


def pure_graph_reference(model, calib_data):
    """Restore the single path without changing or assigning model parameters."""
    model.route.enabled = True
    return model


def pure_weight_closed_form(model, calib_data):
    """Original output-layer weights/bias only, with the actual zero route.

    Its features and bias are all annihilated by the fixed output route, so no
    parameter update inside the fixed graph can distinguish any target inputs.
    The calibration-only normal-preserving least-squares solution is zero.
    """
    import numpy as np
    from nullspace_solver import solve_nullspace
    images = calib_data['images']
    x = normalize(images)
    with torch.no_grad():
        hidden = torch.relu(model.backbone.mid_layer(torch.relu(model.backbone.input_layer(x))))
        target = model.backbone(x)
        normal_features = torch.cat([hidden, torch.ones(len(hidden),1)],dim=1)
    result = solve_nullspace(np.zeros((len(images),257)), target.numpy(), normal_features.numpy())
    delta = torch.as_tensor(result['delta'],dtype=hidden.dtype)
    with torch.no_grad():
        model.backbone.output_layer.weight.add_(delta[:-1].T)
        model.backbone.output_layer.bias.add_(delta[-1])
    return {k:v for k,v in result.items() if k not in {'delta','target_fit'}}


@torch.no_grad()
def predict(model, images, *, normal=False):
    return torch.cat([model(images[s:s+250],normal=normal) for s in range(0,len(images),250)])
