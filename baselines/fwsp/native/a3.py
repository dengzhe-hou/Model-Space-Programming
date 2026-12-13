def apply_patch(model, calib_data):
    inputs = calib_data["input_features"]
    eos = model.generation_config.eos_token_id
    eos = eos[0] if isinstance(eos, (tuple, list)) else eos
    target, protected = [], []
    for start in range(0, len(inputs), 4):
        examples = inputs[start:start+4]
        outputs = model.generate(input_features=examples, max_new_tokens=2, do_sample=False,
                                 num_beams=1, return_timestamps=False, return_dict_in_generate=True,
                                 output_hidden_states=True, output_scores=True)
        step = outputs.decoder_hidden_states[-1][-1][:, -1, :]
        (target if calib_data["kind"][start] == "nonspeech" else protected).append(step)
    x = torch.cat(target)
    logits = model.proj_out(x)
    desired = (logits.amax(dim=1)-logits[:,eos]+1).clamp_min(0)[:,None]
    update = protected_ridge(x, desired, torch.cat(protected))
    model.proj_out.weight[eos].add_(update[:,0].to(model.proj_out.weight))
    return model
