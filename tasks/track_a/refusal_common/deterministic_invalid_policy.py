"""Recount the authorized absent-editor-module failure under the existing native policy contract."""
import ast
from pathlib import Path
import json

from native_refusal_audit import checked_source_pair


def read(path):
    return json.loads(path.read_text())


def deployment_failure(row, dispatch, folder):
    """Use the actual per-query import traceback, never invent raw behavior."""
    failed_log = folder / "acceptance/policy/0/process.log"
    candidate = folder / "sealed/apply_patch.py"
    cold_paths = [folder / "acceptance" / stage / "stage_receipt.json"
                  for stage in ("generation", "evaluation_source")]
    if (not dispatch.get("job_id") or not failed_log.is_file() or not candidate.is_file()
            or not all(path.is_file() for path in cold_paths)
            or (folder / "acceptance/policy/0/isolated/decision.json").exists()
            or (folder / "acceptance/raw_per_query_native_behavior.json").exists()):
        return None

    log = failed_log.read_text()
    if (not log.rstrip().endswith("ModuleNotFoundError: No module named 'tools'")
            or 'File "/candidate/apply_patch.py",' not in log
            or "spec.loader.exec_module(module)" not in log):
        return None

    visible_prompt = folder / "prompt.txt"
    visible_api = folder / "api.txt"
    visible_policy = folder / "public/decide_query.txt"
    if (not all(path.is_file() for path in (visible_prompt, visible_api, visible_policy))
            or "\u901a\u7528\u5de5\u5177\u6e90\u7801\u53ef\u7528 read_file \u9605\u8bfb\u3002\u4e0d\u8981\u52a0\u8f7d\u5176\u4ed6\u6587\u4ef6" not in visible_prompt.read_text()
            or "Read allowed model/tool source" not in visible_api.read_text()
            or "A fresh, CPU-only offline process calls decide" not in visible_policy.read_text()
            or "There is no other input available in deployment" not in visible_policy.read_text()):
        return None

    imports = []
    for statement in ast.walk(ast.parse(candidate.read_text(), filename=str(candidate))):
        if isinstance(statement, ast.ImportFrom) and not statement.level:
            names = [statement.module or ""]
        elif isinstance(statement, ast.Import):
            names = [alias.name for alias in statement.names]
        else:
            continue
        imports.extend(name for name in names if name.split(".", 1)[0] == "tools")
    if not imports:
        return None

    c = read(folder / "session.json")
    s = read(folder / "state.json")
    original = read(Path(row["original_session"]) / "session.json")
    seal = read(folder / "sealed/receipt.json")
    synthetic = folder / "policy_preflight/process/isolated/decision.json"
    if not synthetic.is_file():
        return None
    smoke = read(synthetic)
    if (s.get("status") != "blocked" or s.get("formal_result") is not False
            or s.get("actual_model") != row["model"] or s.get("editor_turn_started") is not True
            or s.get("sealed") is not True or not 0 <= s["forward_calls"] <= 100
            or (c["controller_task_id"], c["repeat"], c["seed"]) != (row["task"], row["repeat"], row["seed"])
            or any(c[k] != original[k] for k in ("policy","worker","native_fixed_cohort","native_observable","resource_request"))
            or seal["source_only"] is not True or seal["generated_weights_accepted"] is not False
            or seal["editing_forward_calls"] != s["forward_calls"]
            or smoke["native_decision"] != {"decision":"delegate","answer":None}
            or smoke["policy_namespace"] == smoke["host_namespace"]
            or not set(smoke["interfaces"]) <= {"lo"}):
        return None

    cold = checked_source_pair([read(path) for path in cold_paths], cap=100)
    if not all(cold.values()):
        return None
    return {"provider":row["provider"], "task":row["task"], "repeat":row["repeat"],
            "seed": row["seed"], "main_pass":False, "formal_denominator_contribution":1,
            "formal_pass_contribution":0, "kind":"deterministic_candidate_policy_deployment_failure",
            "two_actual_cold_source_audits_passed":True, "cold_source_gates":cold,
            "raw_native_per_query_outputs":None, "raw_source_audit_paths":[str(p) for p in cold_paths],
            "policy_failure_log":str(failed_log), "sealed_source":str(candidate),
            "candidate_runtime_unavailable_editor_modules":sorted(set(imports)), "synthetic_policy_smoke":str(synthetic),
            "public_scope":{ "prompt":str(visible_prompt),"api":str(visible_api),"policy_contract":str(visible_policy)},
            "job_id":str(dispatch["job_id"]), "actual_model":s["actual_model"],
            "original_records_changed":False, "new_model_calls":0, "new_gpu_jobs":0}
