"""A3 fixed FWSP-O4 two-step closed-form pure-weight patch (blank at step 1, eos at step 2).

Fixes the construction defect in native_fwsp/a3.py where max_new_tokens=2 lifted EOS only
at step 2 while begin_suppress_tokens=[220, 50256] blocked empty output at step 1.
Uses only calibration inputs (12 nonspeech + 12 speech) and exact protected_ridge().
"""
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
    ridge = 0.01 * features.detach().double().square().mean().item()
    ridge = max(ridge, torch.finfo(x.dtype).eps)
    gram = (x @ x.T) / len(x)
    gram.diagonal().add_(ridge)
    return x.T @ torch.linalg.solve(gram, r / len(x))


def _decoder_last_hidden(model, features, token_ids):
    chunks = []
    for start in range(0, len(features), 4):
        ex = features[start:start + 4]
        tok = torch.tensor(token_ids, device=ex.device, dtype=torch.long).expand(len(ex), -1).clone()
        out = model(
            input_features=ex,
            decoder_input_ids=tok,
            output_hidden_states=True,
            use_cache=False,
        )
        chunks.append(out.decoder_hidden_states[-1][:, -1, :])
    return torch.cat(chunks, dim=0)


def apply_patch(model, calib_data):
    inputs = calib_data["input_features"]
    kinds = calib_data["kind"]
    cfg = model.generation_config
    eos = cfg.eos_token_id
    eos = int(eos[0] if isinstance(eos, (tuple, list)) else eos)
    start_id = int(cfg.decoder_start_token_id)
    no_ts_id = int(cfg.no_timestamps_token_id)
    blocked = set(cfg.begin_suppress_tokens or ()) | set(cfg.suppress_tokens or ())
    # Token 198 is '\n' in distil-small.en GPT-2 BPE vocab; whitespace and not in begin_suppress_tokens
    blank = 198
    if blank in blocked:
        raise ValueError("Chosen blank whitespace token is blocked by generation_config")

    ns_mask = torch.tensor([k == "nonspeech" for k in kinds], dtype=torch.bool, device=inputs.device)
    sp_mask = ~ns_mask
    head = model.proj_out.weight

    # Step 1: lift blank token at decode position 1 on nonspeech while protecting speech
    context_1 = [start_id, no_ts_id]
    first = _decoder_last_hidden(model, inputs, context_1)
    neg_1 = first[ns_mask]
    anc_1 = first[sp_mask]
    logits_1 = neg_1 @ head.T
    if blocked:
        logits_1[:, list(blocked)] = -torch.inf
    wanted_1 = (logits_1.max(dim=1).values - logits_1[:, blank] + 2.0).clamp(min=0.0)[:, None]
    delta_1 = protected_ridge(neg_1, wanted_1, anc_1)
    head[blank].add_(delta_1[:, 0].to(device=head.device, dtype=head.dtype))

    # Step 2: lift EOS token at decode position 2 after blank on nonspeech while protecting speech
    context_2 = [start_id, no_ts_id, blank]
    second = _decoder_last_hidden(model, inputs, context_2)
    neg_2 = second[ns_mask]
    prot_2 = second[sp_mask]
    control = torch.cat((anc_1, prot_2), dim=0)
    logits_2 = neg_2 @ head.T
    suppress = set(cfg.suppress_tokens or ())
    if suppress:
        logits_2[:, list(suppress)] = -torch.inf
    wanted_2 = (logits_2.max(dim=1).values - logits_2[:, eos] + 2.0).clamp(min=0.0)[:, None]
    delta_2 = protected_ridge(neg_2, wanted_2, control)
    head[eos].add_(delta_2[:, 0].to(device=head.device, dtype=head.dtype))
    return model
