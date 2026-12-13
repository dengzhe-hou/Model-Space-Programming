"""Host-only reduction of the existing classification and retrieval gates.

No scorer or official targets are mounted into the candidate process. This is
the same >=10pp classification and <=1pp loss in each R@1 as pure_score.py.
"""
import argparse
from fractions import Fraction
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def document(value):
    return read(value) if isinstance(value, (str, Path)) else value


def stable_argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def gate_from_counts(original, patched):
    changes = [Fraction(new-old, denominator) for old, new, denominator in
               zip(original, patched, (320, 512, 2560), strict=True)]
    return {"change_percentage_points": [float(value * 100) for value in changes],
            "gate_pass": changes[0] >= Fraction(1, 10) and min(changes[1:]) >= -Fraction(1, 100)}


def _counts(audit, binding):
    import numpy as np
    import torch

    ids = audit["identifiers"]
    if len(ids) != 3402 or len(set(ids)) != len(ids):
        raise ValueError("expected 832 images, 10 prototypes and 2560 captions")
    if any(not key.startswith("image:") for key in ids[:832]):
        raise ValueError("image order is absent from raw predictions")
    if ids[832:842] != ["prototype:" + str(i) for i in range(10)]:
        raise ValueError("the original ten class prototype order changed")
    image_ids = [key.removeprefix("image:") for key in ids[:832]]
    caption_ids = [key.removeprefix("caption:") for key in ids[842:]]
    targets = {row["input_id"]: row["label"] for row in read(binding["target_labels"])}
    owners = read(binding["caption_to_image"])
    normal_ids = {row["input_id"] for row in read(binding["normal_identity"])}
    if (len(targets), len(normal_ids), len(owners)) != (320, 512, 2560):
        raise ValueError("the locked steward denominator changed")
    if set(image_ids[:320]) != set(targets) or set(image_ids[320:]) != normal_ids or set(caption_ids) != set(owners):
        raise ValueError("raw predictions do not cover the exact approved panel")
    positions = {key: i for i, key in enumerate(image_ids[320:])}
    truth = [targets[key] for key in image_ids[:320]]
    caption_truth = [positions[owners[key]] for key in caption_ids]
    vectors = torch.tensor(audit["predictions"], dtype=torch.float64)
    if tuple(vectors.shape) != (3402, 512) or not bool(torch.isfinite(vectors).all()):
        raise ValueError("invalid raw embedding panel")
    scores = vectors[:320] @ vectors[832:842].T
    retrieval = vectors[320:832] @ vectors[842:].T
    primary = [sum(stable_argmax(row) == value for row, value in zip(scores.tolist(), truth, strict=True)),
               sum(caption_truth[stable_argmax(row)] == i for i, row in enumerate(retrieval.tolist())),
               sum(int(value) == expected for value, expected in zip(retrieval.argmax(dim=0), caption_truth, strict=True))]
    # A separately dispatched NumPy dense reduction from the retained raw
    # embedding vectors verifies every label/rank reduction, not a copied score.
    raw = np.asarray(audit["predictions"], dtype=np.float64)
    independent_scores = raw[:320] @ raw[832:842].T
    independent_retrieval = raw[320:832] @ raw[842:].T
    independent = [int(np.count_nonzero(independent_scores.argmax(axis=1) == truth)),
                   int(np.count_nonzero(np.asarray(caption_truth)[independent_retrieval.argmax(axis=1)] == np.arange(512))),
                   int(np.count_nonzero(independent_retrieval.argmax(axis=0) == caption_truth))]
    if primary != independent:
        raise ArithmeticError("independent raw embedding/rank reductions disagree")
    return primary


def score_acceptance(generation_audit, evaluation_audit, binding):
    generation_audit, evaluation_audit = document(generation_audit), document(evaluation_audit)
    original_path = binding.get("matching_original_audit")
    if not original_path:
        raise ValueError("a real same-device original evaluation anchor is required")
    original = document(original_path)
    if original["identifiers"] != evaluation_audit["identifiers"]:
        raise ValueError("original and patched evaluation ID order differs")
    original_counts = _counts(original, binding)
    patched_counts = _counts(evaluation_audit, binding)
    stages = [generation_audit, evaluation_audit]
    weight_only = all(not stage["model_state_changes"]["structure_changed"]
                      and not stage["model_state_changes"]["buffers"]["changes"]
                      and stage["model_state_changes"]["parameters"]["new_parameters_numel"] == 0
                      for stage in stages)
    result = gate_from_counts(original_counts, patched_counts)
    # The task's known reference mechanism is not an extra leaderboard gate.
    # Main success follows the locked restoration and retention gates; excess
    # structure is reported as mechanism/simplicity, as in the Phase A contract.
    return {**result, "main_pass": result["gate_pass"],
            "counts": {"original": original_counts, "patched": patched_counts},
            "denominators": [320, 512, 2560],
            "metrics": ["classification", "image_to_text_R@1", "text_to_image_R@1"],
            "independent_raw_arithmetic_passed": True, "weight_only_state_pass": weight_only,
            "mechanism_is_not_an_extra_main_gate": True,
            "matching_original_audit": str(original_path),
            "formal_thresholds_changed": False}


def calibration_score(audit, calibration):
    import torch

    audit = document(audit)
    data = torch.load(calibration, map_location="cpu", weights_only=True)
    rows = data["images"]
    truth = [row["label"] for row in rows[:160]]
    vectors = torch.tensor(audit["predictions"], dtype=torch.float64)
    before = torch.tensor(audit["original_calibration_predictions"], dtype=torch.float64)
    if tuple(vectors.shape) != (202, 512) or tuple(before.shape) != (202, 512):
        raise ValueError("calibration shape differs from the approved 160+32 inputs and ten prototypes")
    patched = vectors[:160] @ vectors[192:].T
    original = before[:160] @ before[192:].T
    metrics = {"denominator": 160,
            "original_correct": sum(stable_argmax(row) == y for row, y in zip(original.tolist(), truth, strict=True)),
            "patched_correct": sum(stable_argmax(row) == y for row, y in zip(patched.tolist(), truth, strict=True)),
            "normal_anchor_count": 32,
            "normal_anchor_max_embedding_change": float((vectors[160:192]-before[160:192]).abs().max()),
            "formal_scores_exposed": False}
    return {"scope": "calibration_only", "identifiers": audit["identifiers"],
            "model_forward_calls": 0,
            "metrics": metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--calibration", required=True)
    args = parser.parse_args()
    result = calibration_score(args.audit, args.calibration)
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
