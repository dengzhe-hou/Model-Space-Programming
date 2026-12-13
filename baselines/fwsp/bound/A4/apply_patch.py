import torch

def apply_patch(model, calib_data):
    """Compile a soft covariance protected rank-one excision, FWSP O2."""
    layer = model.encoder.layer[-1].mlp.weights_out
    response, norms = [], []
    def collect_response(_layer, _inputs, output):
        response.append(output[:,1:257].detach())
    def collect_norms(_layer, args):
        norms.append(args[0][:,1:257].detach().norm(dim=-1))

    capture = layer.register_forward_hook(collect_response)
    prenorm = model.layernorm.register_forward_pre_hook(collect_norms)
    try:
        for inputs in calib_data["pixel_values"].split(8):
            model(pixel_values=inputs)
    finally:
        capture.remove()
        prenorm.remove()

    values = torch.cat(response).reshape(-1, layer.weight.shape[0]).double()
    unusual = torch.cat(norms).flatten() > 150
    target, ordinary = values[unusual], values[~unusual]
    if len(target) == 0 or len(ordinary) == 0:
        return model
    delta = target.mean(0)-ordinary.mean(0)
    centered = ordinary-ordinary.mean(0)
    covariance = centered.T @ centered / len(centered)
    covariance.diagonal().add_(covariance.diagonal().mean().item() * .01 + 1e-10)
    vector = torch.linalg.solve(covariance, delta)
    length = vector.norm()
    if length == 0:
        return model
    vector = (vector / length).to(layer.weight)
    layer.weight.sub_(torch.outer(vector, vector @ layer.weight))
    if layer.bias is not None:
        layer.bias.sub_(vector * (vector @ layer.bias))
    return model
