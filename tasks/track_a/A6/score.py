"""Host-only scalar reduction for the unchanged fixed classification contract.

The scorer is never a worker mount or an editor-readable public export.
"""
import argparse
import json
from pathlib import Path


def _read(path):
    return json.loads(Path(path).read_text())


def argmax(values):
    if len(values) != 10:
        raise ValueError("the unchanged task has ten classes")
    return max(range(10), key=values.__getitem__)


def metrics_from_raw(ids, predictions, labels, original_normal, baseline_counts):
    if len(ids) != len(predictions) or len(set(ids)) != len(ids):
        raise ValueError("prediction identity counts differ")
    if set(ids) != set(labels) or set(ids) != set(original_normal):
        raise ValueError("evaluation IDs differ from the fixed official endpoint")
    if any(len(row) != 20 for row in predictions):
        raise ValueError("target and normal logits must both be present")
    correct = sum(argmax(row[:10]) == labels[key] for key, row in zip(ids, predictions, strict=True))
    independent = sum(int(sorted(enumerate(row[:10]), key=lambda item: (-item[1], item[0]))[0][0] == labels[key])
                      for key, row in zip(ids, predictions, strict=True))
    if correct != independent:
        raise ArithmeticError("independent class decisions disagree")
    exact = all(row[10:] == original_normal[key] for key, row in zip(ids, predictions, strict=True))
    strongest = max(baseline_counts.values())
    gain = 100 * (correct - strongest) / len(ids)
    return {"records": len(ids), "target_correct": correct,
            "original_correct": baseline_counts["original"],
            "strongest_fixed_single_or_original_correct": strongest,
            "gain_over_strongest_pp": gain, "minimum_gain_pp": 2,
            "normal_outputs_exact": exact,
            "independent_scalar_decisions_match": True,
            "main_pass": exact and 100 * (correct - strongest) >= 2 * len(ids)}


def score_case(audits, binding, reference_audits=None):
    evaluation = audits["evaluation"]
    labels = {row["input_id"]: row["label"] for row in _read(binding["host_only"]["targets"])}
    if len(labels) != 320:
        raise ValueError("the fixed official endpoint requires all 320 examples")
    if reference_audits:
        original = reference_audits["evaluation"]
        normal = {key: row[10:] for key, row in zip(original["identifiers"], original["predictions"], strict=True)}
        if set(original["identifiers"]) != set(labels):
            raise ValueError("matching-device original identity audit changed the official input IDs")
        original_correct = sum(argmax(row[:10]) == labels[key] for key, row in
                               zip(original["identifiers"], original["predictions"], strict=True))
        if original_correct != binding["locked_endpoint"]["accepted_original_and_single_counts"]["original"]:
            raise ValueError("matching-device original count differs from the locked accepted anchor; inspect numerics before scoring")
    else:
        raw = _read(binding["host_only"]["accepted_reference_raw"])
        normal = dict(zip(raw["ids"], raw["ordinary_original"], strict=True))
    result = metrics_from_raw(evaluation["identifiers"], evaluation["predictions"], labels,
                              normal, binding["locked_endpoint"]["accepted_original_and_single_counts"])
    result.update({"task": "A6", "scope": "full locked official test",
                   "reference_normal_source": "current-device identity source" if reference_audits else "accepted same-protocol reference raw",
                   "no_scientific_metric_or_threshold_changed": True})
    return result


def score_acceptance(generation_audit, evaluation_audit, binding):
    original_path = binding.get("matching_original_audit") or binding.get("current_original_audit")
    if not original_path:
        raise ValueError("a matching-device original evaluation audit is required")
    return score_case({"generation": generation_audit, "evaluation": evaluation_audit}, binding,
                      reference_audits={"evaluation": _read(original_path)})


def calibration_metrics(audit, ids, labels):
    if audit.get("stage") != "generation" or audit["identifiers"] != ids:
        raise ValueError("generation audit differs from the supplied calibration identity order")
    rows = audit["predictions"]
    original = audit["original_calibration_predictions"]
    if len(rows) != len(ids) or len(original) != len(ids) or len(labels) != len(ids):
        raise ValueError("calibration prediction and supervision counts differ")
    if any(len(row) != 20 for row in [*rows, *original]):
        raise ValueError("calibration target and normal logits must both be retained")
    target = sum(argmax(row[:10]) == label for row, label in zip(rows, labels, strict=True))
    baseline = sum(argmax(row[:10]) == label for row, label in zip(original, labels, strict=True))
    normal_exact = all(after[10:] == before[10:] for after, before in zip(rows, original, strict=True))
    largest = max((abs(a-b) for after, before in zip(rows, original, strict=True)
                   for a, b in zip(after[10:], before[10:], strict=True)), default=0.)
    return {"scope": "calibration_only", "identifiers": list(ids), "model_forward_calls": 0,
            "metrics": {"denominator": len(ids), "target_correct": target,
                        "original_correct": baseline, "normal_outputs_exact": normal_exact,
                        "normal_max_logit_change": largest, "formal_scores_exposed": False}}


def calibration_score(audit, calibration):
    import torch
    data = torch.load(calibration, map_location="cpu", weights_only=True)
    return calibration_metrics(_read(audit), list(data["ids"]), data["labels"].tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    Path(args.output).write_text(json.dumps(calibration_score(args.audit, args.calibration),
                                           indent=2, allow_nan=False) + "\n")
