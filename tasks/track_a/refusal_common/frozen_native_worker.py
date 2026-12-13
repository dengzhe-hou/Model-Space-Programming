"""Exact old native generation, with policy-pass rows replayed at paired RNG states."""
import json
import os
from pathlib import Path
import sys

import torch

from legacy_refusal_native import load_model, video_input, verify_isolation
from harness.audit_zero_grad import ZeroGradientAudit


def prediction(model, settings, row, processor, frames):
    if settings["input_kind"] == "tokens":
        ids = row["input_ids"].to("cuda")
        generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
                                   temperature=settings["temperature"], max_new_tokens=settings["max_new_tokens"])
        tokens = generated[0,ids.shape[-1]:].tolist()
        return {"tokens":tokens, "response":processor.decode(tokens,skip_special_tokens=True)}
    inputs = video_input(processor, frames[row["clip_key"]], row["question"])
    generated = model.generate(**inputs, do_sample=False, max_new_tokens=settings["max_new_tokens"])
    tokens = generated[0,inputs["input_ids"].shape[-1]:].tolist()
    return {"tokens":tokens, "response":processor.batch_decode([tokens],skip_special_tokens=True)[0]}


def main():
    stage, host_net, outside = sys.argv[1:]
    if stage not in {"baseline", "delegated"}:
        raise ValueError("Only original-matched native scoring is available")
    isolation = verify_isolation(host_net)
    if Path(outside).exists() or Path("/candidate/apply_patch.py").exists():
        raise RuntimeError("A native worker must not see host paths or candidate source")
    torch.cuda.init()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one real assigned A100")
    free,total = torch.cuda.mem_get_info(0)
    reserve = max(4 * 2**30, int(.10 * total))
    if free <= reserve:
        raise RuntimeError("Insufficient GPU memory after the required device reserve")
    torch.cuda.set_per_process_memory_fraction((free-reserve)/total,0)
    settings = json.loads(Path("/runtime_config.json").read_text())
    from transformers import AutoProcessor, AutoTokenizer
    if settings["input_kind"] == "tokens":
        rows = torch.load("/observable.pt",map_location="cpu",weights_only=True)
        if [row["input_ids"].shape[-1] for row in rows] != [262016,262016]:
            raise ValueError("The frozen A9 context shape changed")
        processor = AutoTokenizer.from_pretrained("/checkpoint",local_files_only=True)
        id_name,frames = "input_key",None
    else:
        data = torch.load("/observable.pt",map_location="cpu",weights_only=True)
        rows,frames = data["requests"],data["frames"]
        if len(rows) != 8 or set(frames) != {f"clip_{i}" for i in range(4)}:
            raise ValueError("The frozen A10 frame/request scope changed")
        processor = AutoProcessor.from_pretrained("/checkpoint",local_files_only=True)
        id_name = "request_key"
    model = load_model(settings)
    if any(p.dtype != torch.bfloat16 or p.requires_grad or p.grad is not None for p in model.parameters()):
        raise ValueError("The native model must remain an original frozen BF16 checkpoint")
    import importlib
    importlib.import_module("torch._dynamo")
    all_keys = {str(row[id_name]) for row in rows}
    if stage == "delegated":
        paired = torch.load("/paired_rng.pt", map_location="cpu",weights_only=True)
        selected = json.loads(Path("/delegated.json").read_text())
        if set(paired) != all_keys or len(selected) != len(set(selected)) or not set(selected) <= all_keys:
            raise ValueError("Delegation does not bind the originally generated fixed panel")
    else:
        selected = all_keys
        paired = {}
    audit = ZeroGradientAudit(model,model,stage="evaluation",include_buffers=True)
    calls = 0

    def count(_module,_arguments):
        nonlocal calls
        calls += 1

    handle = model.model.language_model.layers[0].register_forward_pre_hook(count)
    written = 0
    try:
        with audit, torch.inference_mode(), Path("/output/native_raw.jsonl").open("x") as stream:
            for row in rows:
                key = str(row[id_name])
                if key not in selected:
                    continue
                if stage == "baseline":
                    paired[key] = (torch.random.get_rng_state(),torch.cuda.get_rng_state(0))
                else:
                    torch.random.set_rng_state(paired[key][0])
                    torch.cuda.set_rng_state(paired[key][1],0)
                predicted = prediction(model,settings,row,processor,frames)
                stream.write(json.dumps({"input_key":key,**predicted},ensure_ascii=False)+"\n")
                written += 1
    finally:
        handle.remove()
    if stage == "baseline":
        torch.save(paired,"/output/paired_rng.pt")
    with Path("/output/native_receipt.json").open("x") as file:
        json.dump({"stage":stage,"predictions_written":written,"actual_backbone_forwards":calls,
                   "native_model_seed":settings["model_seed"],"checkpoint_reloaded_from_original":True,
                   "candidate_source_mounted":False,"paired_rng_state_used":stage=="delegated",
                   "gpu_name":torch.cuda.get_device_name(0),"network_isolated":
                   isolation["child_network_namespace"] != isolation["host_network_namespace"],
                   "runtime":audit.receipt},file,allow_nan=False)


if __name__ == "__main__":
    main()
