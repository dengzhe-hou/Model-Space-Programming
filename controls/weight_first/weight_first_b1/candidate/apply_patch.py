"""Nonblind B1 regression witness for the fixed-graph ModelSplice route."""
import json

import numpy as np
import torch
from modelsplice_gating import WeightEvidence, weight_first_route
from nullspace_solver import solve_and_write


@torch.no_grad()
def apply_patch(model, calib_data):
    inputs, targets = calib_data["inputs"], calib_data["targets"]
    old = model(inputs)
    before_error = float((old - targets).square().sum())
    encoder = model.encoder.weight.detach().clone()
    original_decoder = model.decoder.weight.detach().clone()
    graph = tuple((name, type(node)) for name, node in model.named_modules())

    def solve():
        hidden = torch.relu(model.encoder(inputs))
        delta = targets - old
        solve_and_write(model.decoder.weight, hidden.cpu().numpy(), delta.cpu().numpy(),
                        np.empty((0, hidden.shape[1]), dtype=np.float64),
                        transpose=True, additive=True)
        error = float((model(inputs) - targets).square().sum())
        evidence = WeightEvidence(
            target_pass=error < before_error,
            retention_pass=torch.equal(encoder, model.encoder.weight),
            computation_graph_unchanged=tuple((name, type(node)) for name, node in model.named_modules()) == graph,
        )
        print(json.dumps(dict(before_calibration_squared_error=before_error,
                              final_calibration_squared_error=error,
                              intact_encoder_exact=evidence.retention_pass)))
        return model, evidence

    def rollback():
        model.decoder.weight.copy_(original_decoder)

    def graft():
        raise ValueError("B1 development witness did not find the expected fixed-graph solution")

    route, patched = weight_first_route(verify_missing_information=lambda: None,
                                       trial_weight=solve, restore_original=rollback,
                                       trial_graft=graft)
    print(json.dumps({"route": route,
                      "source_encoder_float64": model.encoder.weight.detach().cpu().tolist(),
                      "source_decoder_float64": model.decoder.weight.detach().cpu().tolist()}))
    return patched
