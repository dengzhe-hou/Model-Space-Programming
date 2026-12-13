import json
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
