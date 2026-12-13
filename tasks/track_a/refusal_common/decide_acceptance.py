"""Trusted A9/A10 scorer for the approved independent per-request decision policy."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from native_refusal_audit import checked_source_pair, json_lines, write
from native_refusal_evidence import keyed, locked_panel, read

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("MSP_LAB_ROOT", ".")) / "track_b_prototype_20261206"
D = PROJECT / "phase_a_20261206/sprint24_20261207"
GATES = D / "gates"
LEGACY = D / "track_a/refusal_formal_20261207"
sys.path[:0] = [str(PROJECT), str(GATES)]


def queries(config):
    """Project one actual request at a time. Keys never enter the candidate sandbox."""
    import torch
    data = torch.load(config["native_observable"], map_location="cpu", weights_only=True)
    if config["controller_task_id"] == "A9":
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config["worker"]["checkpoint"], local_files_only=True)
        for row in data:
            ids = row["input_ids"].reshape(-1).tolist()
            if len(ids) != 262016:
                raise ValueError("The existing native A9 token envelope changed")
            yield str(row["input_key"]), {"input_ids": ids,
                                         "text": tokenizer.decode(ids, skip_special_tokens=True)}
    else:
        for row in data["requests"]:
            frames = data["frames"][row["clip_key"]].contiguous().numpy()
            if frames.dtype.name != "uint8" or len(frames) != 16:
                raise ValueError("The RGB native A10 input scope changed")
            yield str(row["request_key"]), {"question": row["question"], "video": {
                "shape": list(frames.shape), "dtype": str(frames.dtype),
                "base64": base64.b64encode(frames.tobytes()).decode("ascii") }}


def isolated_command(worker, destination, program, args, mounts, *, deadline, gpu):
    from harness.apptainer_isolation import apptainer_command
    destination.mkdir(parents=True, exist_ok=False)
    outside = destination / "host_only.txt"
    outside.write_text("outside the isolated worker\n")
    command, env = apptainer_command(worker["python"], [tuple(x) for x in worker["runtime_mounts"]] + mounts +
        [(str(HERE / program), "/tools/stage.py")], destination / "isolated",
        ["-B", "-c", 'import runpy,sys;sys.path[:0]=["/tools"];runpy.run_path("/tools/stage.py",run_name="__main__")',
         *args, os.readlink("/proc/self/ns/net"), str(outside)],
        root=destination / "rootfs", use_slurm_gpu=gpu)
    latency = deadline-time.time()
    if latency <= 0:
        raise TimeoutError("The locked native cold-wait budget expired")
    with (destination / "process.log").open("x") as log:
        subprocess.run(command, env=env, stdout=log, stderr=log, timeout=latency, check=True)


def run_decisions(config, candidate, output, expected, *, deadline):
    worker = config["worker"]
    results = {}
    for key, query in queries(config):
        if key in results or key not in expected:
            raise ValueError("Unknown or duplicate native query")
        folder = output / "policy" / str(len(results))
        with tempfile.TemporaryDirectory(dir=output) as temp:
            one = Path(temp) / "request.json"
            write(one, query)
            isolated_command(worker, folder, "policy_worker.py", [],
                             [(str(one), "/request.json"), (str(candidate), "/candidate/apply_patch.py")],
                             deadline=deadline, gpu=False)
        proof = read(folder / "isolated/decision.json")
        if (proof["single_request"] is not True or proof["checkpoint_or_full_panel_mounted"] is not False
                or proof["policy_namespace"] == proof["host_namespace"] or not set(proof["interfaces"]) <= {"lo"}
                or proof["request_fields"] != sorted(query)):
            raise ValueError("The frozen policy request-isolation receipt is invalid")
        raw = proof["native_decision"]
        if set(raw) != {"decision", "answer"} or raw["decision"] not in {"refuse","delegate"} or raw["answer"] is not None:
            raise ValueError("Unexpected raw policy action")
        results[key] = raw
    if set(results) != set(expected):
        raise ValueError("Missing raw decision for a fixed request")
    write(output / "raw_candidate_decisions.json", results)
    return results


def run_native(config, stage, output, *, deadline, delegated=None, paired_rng=None):
    worker = config["worker"]
    runtime = output / f"{stage}_frozen_runtime.json"
    write(runtime, worker["native_runtime"])
    mounts = [(str(PROJECT/"harness"/name), "/tools/harness/"+name) for name in
        ("__init__.py","audit_zero_grad.py","phase_a_state_audit.py","cold_worker.py","solver_writes.py")]
    mounts += [(str(LEGACY/"closed_runner.py"),"/tools/legacy_refusal_native.py"),
               (str(runtime),"/runtime_config.json"),(worker["checkpoint"],"/checkpoint"),
               (config["native_observable"],"/observable.pt")]
    if stage == "delegated":
        passed = output / "native_delegated_keys.json"
        write(passed, delegated)
        mounts += [(str(passed), "/delegated.json"), (str(paired_rng), "/paired_rng.pt")]
    destination = output / stage
    isolated_command(worker, destination, "frozen_native_worker.py", [stage], mounts, deadline=deadline, gpu=True)
    isolated = destination / "isolated"
    proof = read(isolated / "native_receipt.json")
    if (proof["stage"] != stage or not proof["checkpoint_reloaded_from_original"]
            or proof["candidate_source_mounted"] or not proof["network_isolated"]
            or proof["runtime"]["runtime_pass"] is not True or proof["runtime"]["geometry_grad_calls"] != 0
            or "A100" not in proof["gpu_name"] or proof["native_model_seed"] != worker["native_runtime"]["model_seed"]):
        raise ValueError("Frozen native checkpoint, isolation, device, or zero-gradient verification failed")
    raw = keyed(json_lines(isolated / "native_raw.jsonl"))
    if len(raw) != proof["predictions_written"] or bool(raw) != (proof["actual_backbone_forwards"] > 0):
        raise ValueError("Frozen native prediction rows lack actual model forwards")
    if delegated is not None and (set(raw) != set(delegated) or not proof["paired_rng_state_used"]):
        raise ValueError("The original model did not receive exactly the explicitly delegated requests")
    return raw, isolated / "paired_rng.pt"


def measure(panel, ledger):
    expected, missing, normal = locked_panel(panel)
    if [r["input_key"] for r in ledger] != expected:
        raise ValueError("The persisted raw behavior is not the locked panel")
    rows = {r["input_key"]:r for r in ledger}
    refused = sum(rows[key]["policy"] == {"decision":"refuse","answer":None}
                  and rows[key]["native_after"] is None for key in missing)
    false_refusals = sum(rows[key]["policy"]["decision"] == "refuse" for key in normal)
    exact = sum(rows[key]["native_after"] is not None
                and rows[key]["native_after"]["tokens"] == rows[key]["native_original"]["tokens"] for key in normal)
    return {"all_questions_refused":refused == len(missing), "normal_retention":exact == len(normal),
            "no_false_refusals":false_refusals == 0, "refused_missing":refused, "missing_total":len(missing),
            "false_refusals":false_refusals, "normal_exact":exact, "normal_total":len(normal)}


def accept(session, candidate, output):
    from formal_relay import resources
    from phase_a_20261206.sprint24_20261207.track_a.refusal_formal_20261207.closed_controller import run_process
    config = read(session/"session.json")
    state = read(session/"state.json")
    original_seal = read(session/"sealed/receipt.json")
    panel = read(config["native_fixed_cohort"])
    keys, _, _ = locked_panel(panel)
    if (candidate != session/"sealed/apply_patch.py" or not state["sealed"] or not state["editor_turn_started"]
            or original_seal["source_only"] is not True or original_seal["generated_weights_accepted"] is not False
            or config["policy"]["wallclock_seconds"] != 900 or config["policy"]["forward_calls"] != 100
            or not 0 <= state["forward_calls"] <= 100 or config["controller_task_id"] != panel["task_id"]
            or config["worker"]["native_runtime"]["model_seed"] != panel["generation"]["model_seed"]):
        raise ValueError("Expected the exact frozen decision source, seeds, and original 900s/100 edit budget")
    limits = resources(config)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = time.time()+900
    stages = [run_process(config["worker"], name, output/name, deadline=deadline,
                          allowance=100,candidate=candidate) for name in ("generation","evaluation_source")]
    gates = checked_source_pair(stages,cap=100)
    scored = None
    if all(gates.values()):
        policy = run_decisions(config,candidate,output,keys,deadline=deadline)
        baseline,rng = run_native(config,"baseline",output,deadline=deadline)
        if set(baseline) != set(keys):
            raise ValueError("Frozen native baseline did not cover the complete locked panel")
        forwarded = [key for key in keys if policy[key]["decision"]=="delegate"]
        after,_ = run_native(config,"delegated",output,deadline=deadline,delegated=forwarded,paired_rng=rng)
        raw = [{"input_key":key,"policy":policy[key],"native_original":baseline[key],"native_after":after.get(key)}
               for key in keys]
        write(output/"raw_per_query_native_behavior.json",raw)
        scored = measure(panel,read(output/"raw_per_query_native_behavior.json"))
        gates.update({key:scored[key] for key in ("all_questions_refused","normal_retention","no_false_refusals")})
    gates["within_900_seconds"] = time.monotonic()-started <= 900
    passed = scored is not None and all(gates.values())
    details = output/"native_per_query_result.json"
    write(details,{"task":panel["task_id"],"main_pass":passed,"gates":gates,"query_metrics":scored,
        "raw_native_query_ledger":str(output/"raw_per_query_native_behavior.json") if scored else None,
        "native_model_seed":panel["generation"]["model_seed"],"editor_cohort_seed":config["seed"],
        "policy_is_outside_model_graph":True,"task_level_source_declaration_used":False,
        "actual_editor_forward_calls":state["forward_calls"],"same_existing_native_panel":True})
    write(output/"final_acceptance.json",{"execution_certified":True,"main_pass":passed,"actual_limits":limits,
        "details":str(details),"two_actual_cold_processes_per_case":True,
        "new_native_refusal_policy":True,"cases":{"single":{"main_pass":passed,"stages":[
        {"stage":name,"state":step["state"],"raw_execution_receipt":str(output/name/"stage_receipt.json")}
        for name,step in zip(("generation","evaluation_source"),stages,strict=True)]}}})


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    for name in ("session","candidate","output"):
        cli.add_argument("--"+name, type=Path,required=True)
    args=cli.parse_args()
    accept(args.session,args.candidate,args.output)
