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
