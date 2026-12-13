import numpy as np
import torch
from nullspace_solver import solve_and_write
def apply_patch(model, calib_data):
    with torch.no_grad():
        prediction = model(calib_data['inputs'])
        residual = calib_data['target'] - prediction
        solve_and_write(model.readout_bias, np.ones((len(prediction),1)),
            residual.double().cpu().numpy(), np.zeros((len(prediction),1)))
    return model
