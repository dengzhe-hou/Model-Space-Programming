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
