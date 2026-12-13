import numpy as np
import torch
from nullspace_solver import solve_and_write
def apply_patch(model, calib_data):
    with torch.no_grad():
        design = model.features(calib_data['inputs'])
        residual = calib_data['target'] - model.readout(design)
        solve_and_write(model.readout.weight, design.double().cpu().numpy(),
            residual.double().cpu().numpy(), np.empty((0,design.shape[1])), transpose=True)
    return model
