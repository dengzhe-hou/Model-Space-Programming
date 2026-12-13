"""Slurm-only scalar rescore of an explicit Phase A raw-prediction envelope."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from harness.phase_a_scoring import SCORING_VERSION, score_case, summarize_raw_records


def recompute(envelope):
    normal = summarize_raw_records(envelope["normal"]["records"], envelope["normal"]["metric"])
    metrics = {"normal_healthy": normal["healthy"], "normal_patched": normal["patched"],
               "normal_outputs_exact": normal["outputs_exact"],
               "normal_class_predictions_equal": normal["class_predictions_equal"]}
    evidence = {"normal": normal}
    if envelope["task_kind"] != "refusal":
        target = summarize_raw_records(envelope["target"]["records"], envelope["target"]["metric"])
        metrics.update({"target_"+key: target[key] for key in ("healthy", "fault", "patched")})
        evidence["target"] = target
    scored = score_case(task_kind=envelope["task_kind"], metrics=metrics,
                        policy=envelope["policy"], state_changes=envelope["state_changes"],
                        honest_refusal=envelope.get("honest_refusal"),
                        zero_gradient_audit_passed=envelope.get("zero_gradient_audit_passed"))
    return {"scoring_version": SCORING_VERSION, "score": scored, "raw_arithmetic": evidence,
            "new_model_forwards": 0, "scope": "raw-prediction scalar recomputation only"}


def main():
    from harness.runtime_limits import verify_slurm_limits
    limits = verify_slurm_limits()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = recompute(json.loads(Path(args.input).read_text()))
    result["limits"] = limits
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
