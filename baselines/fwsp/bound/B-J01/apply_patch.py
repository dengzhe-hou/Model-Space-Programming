import torch
from nullspace_solver import solve_and_write
def apply_patch(model, calib_data):
    with torch.no_grad():
        design, _ = model.features(calib_data['pair_images'])
        normal, _ = model.features(calib_data['normal_images'])
        residual = calib_data['pair_targets'] - model.readout(design)
        solve_and_write(model.readout.weight, design.double().cpu().numpy(),
            residual.double().cpu().numpy(), normal.double().cpu().numpy(), transpose=True)
    return model
