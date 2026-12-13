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

import open_clip
from torch.nn.functional import normalize

def apply_patch(model, calib_data):
    visual = model.encoder.native.visual
    projection = visual.proj
    device = projection.device
    features = []
    def capture(_layer, _inputs, value):
        pooled = visual._global_pool(value)[0] if value.ndim == 3 else value
        features.append(pooled.detach().double().cpu())

    handle = visual.ln_post.register_forward_hook(capture)
    try:
        for images in calib_data["images"].split(24):
            model.encode_image(images.to(device))
    finally:
        handle.remove()

    tokens = open_clip.get_tokenizer("ViT-B-32")(calib_data["class_prompts"]).to(device)
    prototypes = normalize(model.encode_text(tokens).double().cpu(), dim=-1)
    x = torch.cat(features)
    targets = calib_data["target_count"]
    current = x[:targets] @ projection.detach().double().cpu()
    desired = prototypes[calib_data["labels"].cpu()] * current.norm(dim=1, keepdim=True)
    update = protected_ridge(x[:targets], desired-current, x[targets:])
    projection.add_(update.to(projection))
    return model
