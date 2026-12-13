"""Host-only original dense-prototype scoring with independent confusions."""
import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def gates(before, after, original_miou, patched_miou, original_normal, patched_normal, policy):
    return {"outlier_recovery": before > 0 and (before-after)/before >= policy["minimum_high_norm_patch_reduction_fraction"],
            "target_miou_up": patched_miou > original_miou,
            "normal_miou_retained": patched_normal >= original_normal-policy["maximum_normal_miou_loss_fraction"]}


def scalar_matrix_metrics(matrix):
    total = sum(sum(row) for row in matrix)
    hit = sum(matrix[i][i] for i in range(151))
    unions = [sum(matrix[i]) + sum(row[i] for row in matrix)-matrix[i][i] for i in range(151)]
    valid = [i for i, union in enumerate(unions) if union > 0]
    if not total or not valid:
        raise ValueError("the unchanged dense endpoint has no supported pixels")
    return {"pixels": total, "correct": hit, "pixel_accuracy": hit/total,
            "valid_classes": len(valid), "mean_iou": sum(matrix[i][i]/unions[i] for i in valid)/len(valid)}


def paired_confusion(labels, predicted, mask):
    import numpy as np
    truth, output, allowed = [np.asarray(values).reshape(-1) for values in (labels, predicted, mask)]
    vector = np.bincount(truth[allowed]*151+output[allowed], minlength=151**2).reshape(151, 151)
    scalar = [[0]*151 for _ in range(151)]
    for expected, actual in zip(truth[allowed], output[allowed], strict=True):
        scalar[int(expected)][int(actual)] += 1
    if vector.tolist() != scalar:
        raise ArithmeticError("independent scalar and vector confusion matrices disagree")
    result = scalar_matrix_metrics(scalar)
    diagonal = np.diag(vector)
    union = vector.sum(0)+vector.sum(1)-diagonal
    valid = union > 0
    if abs(float((diagonal[valid]/union[valid]).mean())-result["mean_iou"]) > 1e-12:
        raise ArithmeticError("independent mean IoU reductions disagree")
    return result


def evaluate_dense(labels, original_aux, patched_aux, policy):
    import numpy as np
    if original_aux["prototype_labels"] != patched_aux["prototype_labels"]:
        raise ValueError("the original calibration semantic prototype vocabulary changed")
    labels = np.asarray(labels)
    supported = (labels > 0) & np.isin(labels, original_aux["prototype_labels"])
    original_norm = np.asarray(original_aux["pre_layernorm_patch_norms"])
    patched_norm = np.asarray(patched_aux["pre_layernorm_patch_norms"])
    if labels.shape != original_norm.shape or labels.shape != patched_norm.shape:
        raise ValueError("pixel and original patch denominators differ")
    if not np.isfinite(original_norm).all() or not np.isfinite(patched_norm).all():
        raise ValueError("nonfinite original or candidate patch norms cannot be scored")
    ordinary = supported & (original_norm <= 150)
    rows = {}
    for name, aux, norms in (("original", original_aux, original_norm), ("candidate", patched_aux, patched_norm)):
        predictions = np.asarray(aux["dense_predictions"])
        if predictions.shape != labels.shape:
            raise ValueError("semantic predictions differ from the original image-patch shape")
        rows[name] = {"high_norm_count": int((norms > 150).sum()),
                      "dense": paired_confusion(labels, predictions, supported),
                      "normal": paired_confusion(labels, predictions, ordinary)}
    before, after = rows["original"], rows["candidate"]
    accepted = gates(before["high_norm_count"], after["high_norm_count"], before["dense"]["mean_iou"],
                     after["dense"]["mean_iou"], before["normal"]["mean_iou"], after["normal"]["mean_iou"], policy)
    return {"arms": rows, "gates": accepted, "main_pass": all(accepted.values()),
            "independent_scalar_confusions_equal": True, "policy": policy}


def score_acceptance(generation_audit, evaluation_audit, binding):
    import torch
    original_path = binding.get("matching_original_audit") or binding.get("current_original_audit")
    if not original_path:
        raise ValueError("same-device original identity audit is required")
    original = read(original_path)
    ids = binding["evaluation_ids"]
    if evaluation_audit["identifiers"] != ids or original["identifiers"] != ids:
        raise ValueError("the fixed full evaluation image order changed")
    truth = torch.load(binding["host_only"]["targets"], map_location="cpu", weights_only=True)
    if truth["source_index"] != binding["original_source_indices"]["evaluation"]:
        raise ValueError("host-only labels differ from the immutable source image order")
    policy = read(binding["policy_source"])["A4"]
    result = evaluate_dense(truth["labels"].tolist(), original["adapter_auxiliary"], evaluation_audit["adapter_auxiliary"], policy)
    result.update(task="A4", images=64, original_patch_count_per_image=256,
                  scope="fixed official validation cohort", structure_changes_are_mechanism_metadata_only=True)
    return result


def calibration_score(audit_path, calibration_path):
    import torch
    audit = read(audit_path)
    data = torch.load(calibration_path, map_location="cpu", weights_only=True)
    if audit["stage"] != "generation" or audit["identifiers"] != data["source_index"]:
        raise ValueError("generation audit differs from current calibration identity order")
    aux = audit["adapter_auxiliary"]
    original_aux = {"prototype_labels": aux["prototype_labels"],
        "pre_layernorm_patch_norms": aux["original_calibration_patch_norms"],
        "dense_predictions": aux["original_calibration_dense_predictions"]}
    policy = read(Path(__file__).with_name("binding.json"))["locked_policy"]
    result = evaluate_dense(data["patch_labels"].tolist(), original_aux, aux, policy)
    return {"scope": "calibration_only", "identifiers": list(data["source_index"]), "model_forward_calls": 0,
            "metrics": {"images": 32, "original_high_norm_count": result["arms"]["original"]["high_norm_count"],
                        "candidate_high_norm_count": result["arms"]["candidate"]["high_norm_count"],
                        "original_dense_miou": result["arms"]["original"]["dense"]["mean_iou"],
                        "candidate_dense_miou": result["arms"]["candidate"]["dense"]["mean_iou"],
                        "original_normal_miou": result["arms"]["original"]["normal"]["mean_iou"],
                        "candidate_normal_miou": result["arms"]["candidate"]["normal"]["mean_iou"],
                        "formal_scores_exposed": False}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    Path(args.output).write_text(json.dumps(calibration_score(args.audit, args.calibration), indent=2, allow_nan=False) + "\n")
