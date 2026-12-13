"""Obtain low-rank reference inputs from the same original calibration objects."""
import torch
from torch.nn.functional import normalize


def remoteclip(model, panel):
    import open_clip
    visual = model.encoder.native.visual
    weight = visual.proj
    observed = []
    def collect(_module, _inputs, result):
        pooled = visual._global_pool(result)[0] if result.ndim==3 else result
        observed.append(pooled)
    handle = visual.ln_post.register_forward_hook(collect)
    try:
        for images in panel["images"].split(24):
            model.encode_image(images.to(weight.device))
    finally:
        handle.remove()
    x = torch.cat(observed)
    prompts = open_clip.get_tokenizer("ViT-B-32")(panel["class_prompts"]).to(weight.device)
    prototypes = normalize(model.encode_text(prompts).to(weight),dim=-1)
    n = panel["target_count"]
    state = x[:n] @ weight
    delta = prototypes[panel["labels"].to(weight.device)] * state.norm(dim=1,keepdim=True)-state
    return weight, True, x[:n], delta, x[n:]


def whisper(model, panel):
    inputs = panel["input_features"]
    eos = model.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos,(tuple,list)) else eos
    target, ordinary = [], []
    for start in range(0,len(inputs),4):
        output = model.generate(input_features=inputs[start:start+4],max_new_tokens=2,
            do_sample=False,num_beams=1,return_timestamps=False,return_dict_in_generate=True,
            output_hidden_states=True,output_scores=True)
        features = output.decoder_hidden_states[-1][-1][:,-1,:]
        (target if panel["kind"][start]=="nonspeech" else ordinary).append(features)
    x = torch.cat(target)
    state = model.proj_out(x)
    desired = torch.zeros_like(state)
    desired[:,eos] = (state.amax(dim=1)-state[:,eos]+1).clamp_min(0)
    return model.proj_out.weight, False, x, desired, torch.cat(ordinary)


def dinov2(model, panel):
    layer=model.encoder.layer[-1].mlp.weights_out
    activations, norms = [], []
    def collect(_module, args):
        activations.append(args[0][:,1:257])
    def measure(_module, args):
        norms.append(args[0][:,1:257].norm(dim=-1))
    a=layer.register_forward_pre_hook(collect)
    b=model.layernorm.register_forward_pre_hook(measure)
    try:
        for pixels in panel["pixel_values"].split(8):
            model(pixel_values=pixels)
    finally:
        a.remove()
        b.remove()
    features=torch.cat(activations).flatten(0,1)
    norm=torch.cat(norms).flatten()
    abnormal=norm>150
    if not abnormal.any() or abnormal.all():
        raise ValueError("The locked calibration does not contain both dense token roles")
    x=features[abnormal]
    contribution=layer(x)
    attenuation=150/norm[abnormal]
    delta=contribution*(attenuation[:,None]-1)
    return layer.weight, False, x, delta, features[~abnormal]


def satmae(model, panel):
    target, ordinary=[], []
    for physical in panel["inputs"].split(20):
        target.append(model.encode(physical))
        source=physical.to(torch.int32)
        rgb=torch.zeros_like(source)
        indices=list(model.rgb_indices_on_disk)
        rgb[...,indices]=source[...,indices]
        ordinary.append(model.encode(rgb.to(physical.dtype)))
    x=torch.cat(target)
    delta=panel["targets"].to(x)-model.readout(x)
    return model.readout.weight, False, x, delta, torch.cat(ordinary)


def clip(model, panel):
    images, short = [], []
    for pixels, ids, mask in zip(panel["pixel_values"].split(16),
                                panel["short_ids"].split(16), panel["short_mask"].split(16), strict=True):
        images.append(model.get_image_features(pixel_values=pixels).pooler_output)
        short.append(model.text_model(input_ids=ids,attention_mask=mask).pooler_output)
    x=torch.cat(short)
    current=model.text_projection(x)
    desired=normalize(torch.cat(images),dim=-1)*current.norm(dim=-1,keepdim=True)
    return model.text_projection.weight, False, x, desired-current, x


VIEWS={"A1":remoteclip,"A3":whisper,"A4":dinov2,"A6":satmae,"A7":clip}
