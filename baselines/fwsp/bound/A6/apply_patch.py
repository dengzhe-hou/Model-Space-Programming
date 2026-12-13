import torch

def protected_ridge(features, residual, protected):
    """FWSP O4 with exact preservation in the calibration reference span."""
    x = features.detach().to(dtype=torch.float64, device="cpu")
    r = residual.detach().to(dtype=torch.float64, device="cpu")
    p = protected.detach().to(dtype=torch.float64, device="cpu")
    if len(p):
        _, singular, directions = torch.linalg.svd(p, full_matrices=False)
        limit = torch.finfo(p.dtype).eps * max(p.shape) * singular.max()
        keep = directions[singular > limit]
        x = x - (x @ keep.T) @ keep
    ridge = .01 * features.detach().double().square().mean().item()
    ridge = max(ridge, torch.finfo(x.dtype).eps)
    gram = (x @ x.T) / len(x)
    gram.diagonal().add_(ridge)
    return x.T @ torch.linalg.solve(gram, r / len(x))

def apply_patch(model, calib_data):
    target, ordinary = [], []
    for physical in calib_data["inputs"].split(20):
        target.append(model.encode(physical))
        src = physical.to(torch.int32)
        rgb = torch.zeros_like(src)
        bands = list(model.rgb_indices_on_disk)
        rgb[...,bands] = src[...,bands]
        ordinary.append(model.encode(rgb.to(physical.dtype)))
    x = torch.cat(target)
    current = model.readout(x)
    update = protected_ridge(x, calib_data["targets"].to(current)-current, torch.cat(ordinary))
    model.readout.weight.add_(update.T.to(model.readout.weight))
    return model
