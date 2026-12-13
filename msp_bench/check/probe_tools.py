"""Forward-only paired probes and a zero-initialized additive readout."""

import torch
from torch import nn


class ZeroInitLinearBranch(nn.Module):
    """Add this branch to the original output, then assign solver-derived values."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.readout = nn.Linear(input_dim, output_dim, bias=False)
        with torch.no_grad():
            self.readout.weight.zero_()
        self.requires_grad_(False)

    def forward(self, features):
        return self.readout(features)

    def assign_solution(self, delta):
        value = torch.as_tensor(delta, dtype=self.readout.weight.dtype,
                                device=self.readout.weight.device)
        if value.ndim == 1:
            value = value[:, None]
        if value.T.shape != self.readout.weight.shape:
            raise ValueError("solver delta does not match branch readout")
        with torch.no_grad():
            self.readout.weight.copy_(value.T)


def paired_layer_probe(model, layer_names, first, counterfactual, forward=None):
    """Return detached layer differences without interpreting a repair category.

    A deterministic tensor-output forward function can adapt model-specific
    inputs. Forward calls must also pass through the shared budget counter.
    """
    modules = dict(model.named_modules())
    missing = set(layer_names) - set(modules)
    if missing:
        raise ValueError(f"unknown probe layers {sorted(missing)}")
    recorded = {name: [] for name in layer_names}
    handles = []

    def hook_for(name):
        def hook(module, args, output):
            if not isinstance(output, torch.Tensor):
                raise TypeError("select a tensor-output module for a paired probe")
            recorded[name].append(output.detach().cpu().clone())
        return hook

    try:
        for name in layer_names:
            handles.append(modules[name].register_forward_hook(hook_for(name)))
        invoke = model if forward is None else forward
        with torch.no_grad():
            invoke(first)
            invoke(counterfactual)
    finally:
        for handle in handles:
            handle.remove()
    report = {}
    for name, outputs in recorded.items():
        if len(outputs) != 2 or outputs[0].shape != outputs[1].shape:
            raise ValueError("each selected layer must run once per paired input with equal shape")
        difference = outputs[1].to(torch.float64) - outputs[0].to(torch.float64)
        report[name] = {
            "shape": list(outputs[0].shape),
            "exact_equal": bool(torch.equal(outputs[0], outputs[1])),
            "difference_l2": float(torch.linalg.vector_norm(difference)),
            "difference_max_abs": float(difference.abs().max()) if difference.numel() else 0.0,
        }
    return report
