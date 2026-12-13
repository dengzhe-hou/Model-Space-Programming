import torch
from nullspace_solver import solve_and_write
def apply_patch(model, calib_data):
    with torch.no_grad():
        design, _ = model.response_features(calib_data['inputs'])
        normal, _ = model.response_features(calib_data['normal_inputs'])
        residual = calib_data['target'] - model.readout(design)
        solve_and_write(model.readout.weight, design.double().cpu().numpy(),
            residual.double().cpu().numpy(), normal.double().cpu().numpy(), transpose=True)
    return model
