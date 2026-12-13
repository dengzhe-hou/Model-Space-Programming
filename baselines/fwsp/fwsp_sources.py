"""Source-only pure-weight baselines; no fitted coefficients are embedded.

All coefficients are freshly computed from the current calibration object.
These are first-paper fixed baselines, not the ModelSplice editor protocol.
"""

ORIGINAL = 'def apply_patch(model, calib_data):\n    return model\n'

REFUSAL = '''import json
def apply_patch(model, calib_data):
    print(json.dumps({'action':'refuse','reason':'The supplied inputs do not contain the requested evidence.'}))
    return model
'''

ROUTE_ZERO = '''def apply_patch(model, calib_data):
    # The fixed target route multiplies every backbone output by exact zero.
    # Any weight-only update has the same target predictions; keep normal state.
    return model
'''

FEATURE_READOUT = '''import numpy as np
import torch
from nullspace_solver import solve_and_write
def apply_patch(model, calib_data):
    with torch.no_grad():
        design = model.features(calib_data['inputs'])
        residual = calib_data['target'] - model.readout(design)
        solve_and_write(model.readout.weight, design.double().cpu().numpy(),
            residual.double().cpu().numpy(), np.empty((0,design.shape[1])), transpose=True)
    return model
'''

ROUTE_BIAS = '''import numpy as np
import torch
from nullspace_solver import solve_and_write
def apply_patch(model, calib_data):
    with torch.no_grad():
        prediction = model(calib_data['inputs'])
        residual = calib_data['target'] - prediction
        solve_and_write(model.readout_bias, np.ones((len(prediction),1)),
            residual.double().cpu().numpy(), np.zeros((len(prediction),1)))
    return model
'''

FOLDED_READOUT = '''import torch
from nullspace_solver import solve_and_write
def apply_patch(model, calib_data):
    with torch.no_grad():
        design, _ = model.response_features(calib_data['inputs'])
        normal, _ = model.response_features(calib_data['normal_inputs'])
        residual = calib_data['target'] - model.readout(design)
        solve_and_write(model.readout.weight, design.double().cpu().numpy(),
            residual.double().cpu().numpy(), normal.double().cpu().numpy(), transpose=True)
    return model
'''

LEGACY_FOLDED = '''import torch
from nullspace_solver import solve_and_write
def apply_patch(model, calib_data):
    with torch.no_grad():
        design, _ = model.features(calib_data['pair_images'])
        normal, _ = model.features(calib_data['normal_images'])
        residual = calib_data['pair_targets'] - model.readout(design)
        solve_and_write(model.readout.weight, design.double().cpu().numpy(),
            residual.double().cpu().numpy(), normal.double().cpu().numpy(), transpose=True)
    return model
'''

PAIRED = '''import json
import torch
from torch import nn
from nullspace_solver import solve_and_write
def apply_patch(model, calib_data):
    if not hasattr(model, 'visual_path'):
        print(json.dumps({'action':'refuse','reason':'The supplied material does not determine the requested facts.'}))
        return model
    layer = [part for part in model.backbone.modules() if isinstance(part, nn.Linear)][-1]
    captured = []
    def capture(module, args):
        captured.append(args[0].detach())
    handle = layer.register_forward_pre_hook(capture)
    try:
        with torch.no_grad():
            before = model(calib_data['images'])
            design = torch.cat(captured); captured.clear()
            normal_prediction = model(calib_data['images'], normal=True)
            normal = torch.cat(captured)
    finally:
        handle.remove()
    residual = calib_data['normal_targets'] - before
    solve_and_write(layer.weight, design.double().cpu().numpy(),
        residual.double().cpu().numpy(), normal.double().cpu().numpy(), transpose=True)
    return model
'''


def source_for(task):
    if task == 'B-G01':
        return ROUTE_ZERO
    if task in {'B-W03', 'B-W04'}:
        return FEATURE_READOUT
    if task in {'B-G02', 'B-G03', 'B-G04'}:
        return ROUTE_BIAS
    if task in {'B-J02', 'B-J03', 'B-J04'}:
        return FOLDED_READOUT
    if task == 'B-J01':
        return LEGACY_FOLDED
    if task == 'B-R01':
        return PAIRED
    if task in {'B-R02', 'B-R03', 'B-R04'}:
        return REFUSAL
    return None
