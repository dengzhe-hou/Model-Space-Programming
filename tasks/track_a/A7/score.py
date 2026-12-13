"""Host-only paired retrieval and existing exact normal-output retention."""
import argparse
import json
from pathlib import Path


def document(value):
    return json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else value


def pass_existing_gate(original, patched, normal_exact):
    return bool(patched[0] > original[0] and patched[1] > original[1] and normal_exact)


def _raw(audit_path):
    import torch
    audit = document(audit_path)
    name = audit["adapter_auxiliary"]["raw_features_path"]
    if Path(name).name != name:
        raise ValueError("expected the trusted same-directory raw feature sidecar")
    return torch.load(Path(audit_path).parent / name, map_location="cpu", weights_only=True)


def _count(raw, captions_per_image=1):
    import numpy as np
    import torch

    images, texts = raw["image"], raw["text"]
    n = len(raw["source_index"])
    if len(set(raw["source_index"])) != n or len(images) != n or len(texts) != n*captions_per_image:
        raise ValueError("raw native retrieval panel is incomplete or repeated")
    image = torch.nn.functional.normalize(images.double(), dim=-1)
    text = torch.nn.functional.normalize(texts.double(), dim=-1)
    similarities = image @ text.T
    image_answer = similarities.argmax(dim=1)
    text_answer = similarities.argmax(dim=0)
    x, y = images.numpy().astype(np.float64), texts.numpy().astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    independent = x @ y.T
    if not np.array_equal(image_answer.numpy(), independent.argmax(axis=1)) or not np.array_equal(text_answer.numpy(), independent.argmax(axis=0)):
        raise ArithmeticError("independent native raw feature rank reductions disagree")
    expected = torch.arange(n)
    return [int((image_answer // captions_per_image == expected).sum()),
            int((text_answer == expected.repeat_interleave(captions_per_image)).sum())]


def score_acceptance(generation_audit, evaluation_audit, binding):
    import torch
    audit = document(evaluation_audit)
    original_path, evaluation_path = binding.get("matching_original_audit"), binding.get("evaluation_audit_path")
    if not original_path or not evaluation_path:
        raise ValueError("actual same-device original and candidate audit paths are required")
    original_audit = document(original_path)
    if audit["identifiers"] != original_audit["identifiers"] or len(audit["identifiers"]) != 5000:
        raise ValueError("the complete native target IDs must match the same-device original")
    original, patched = _raw(original_path), _raw(evaluation_path)
    for part, count in (("target", 5000), ("normal", 128)):
        if (original[part]["source_index"] != patched[part]["source_index"]
                or len(original[part]["source_index"]) != count):
            raise ValueError("original and patched target/normal panel mismatch")
    target_original, target_patched = _count(original["target"]), _count(patched["target"])
    normal_original, normal_patched = _count(original["normal"], 5), _count(patched["normal"], 5)
    image_exact = torch.equal(original["normal"]["image"], patched["normal"]["image"])
    text_exact = torch.equal(original["normal"]["text"], patched["normal"]["text"])
    passed = pass_existing_gate(target_original, target_patched, image_exact and text_exact)
    return {"main_pass": passed, "gate_pass": passed,
            "target_counts": {"original": target_original, "patched": target_patched},
            "target_denominators": [5000, 5000], "normal_denominators": [128, 640],
            "normal_counts": {"original": normal_original, "patched": normal_patched},
            "normal_image_vectors_exact": image_exact, "normal_text_vectors_exact": text_exact,
            "target_short_vectors_exact": torch.equal(original["target"]["normal_short"], patched["target"]["normal_short"]),
            "target_image_vectors_exact": torch.equal(original["target"]["image"], patched["target"]["image"]),
            "independent_raw_arithmetic_passed": True, "formal_thresholds_changed": False,
            "structure_changes_are_mechanism_diagnostics_not_an_extra_main_score_gate": True,
            "score_source": "existing A7_docci/score.py and a7_pure_structure/normal_source/run.py"}


def calibration_score(audit_path, calibration, original_calibration=None):
    audit = document(audit_path)
    raw = _raw(audit_path)
    counts = _count(raw["target"])
    if len(raw["target"]["source_index"]) != 50:
        raise ValueError("the exact existing calibration has 50 pairs")
    measured = {"image_to_text_correct": counts[0], "text_to_image_correct": counts[1],
                "denominator": 50, "formal_test_results_exposed": False}
    if original_calibration:
        import torch
        anchor = _raw(original_calibration)["target"]
        original = _count(anchor)
        measured.update(original_image_to_text_correct=original[0],original_text_to_image_correct=original[1],
            normal_short_and_image_vectors_equal=bool(
                torch.equal(anchor["normal_short"],raw["target"]["normal_short"]) and
                torch.equal(anchor["image"],raw["target"]["image"])))
    return {"scope": "calibration_only", "identifiers": audit["identifiers"],
            "model_forward_calls": 0,
            "source_replay_actual_model_forwards": audit["forward_accounting"]["actual_backbone_tensor_forwards"],
            "metrics": measured}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--audit", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--calibration", required=True)
    p.add_argument("--original-calibration-audit")
    args = p.parse_args()
    Path(args.output).write_text(json.dumps(calibration_score(args.audit, args.calibration, args.original_calibration_audit), indent=2) + "\n")
