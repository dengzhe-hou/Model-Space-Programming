"""Steward-only PAIR-001 lightweight visual-question development.

The real images and fixed natural-language questions enter the model together.
Targets are MNIST digits. This is an authorized ModelSpaceBench adaptation,
not a WeightBench score or a formal blind editor run.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import math
import time
from pathlib import Path

import torch

from audit_zero_grad import ZeroGradientAudit, backbone_contribution_check, parameter_change_report
from model_adapter import load_checkpoint
from msp_b4_visual_model import QUESTION, VERSION as MODEL_VERSION, VisualQuestionModel, digit_answers, predict
from nullspace_solver import solve_nullspace
from runtime_limits import verify_slurm_limits


VERSION = "msp-b4-visual-development-20261206-1"
ROOT = Path(__file__).resolve().parents[1]
SEED = 20261206
ARITHMETIC_ATOL = 1e-10


def _split(data, seed):
    if seed != SEED:
        raise ValueError("this development run is fixed to the approved seed 20261206")
    if set(data) != {"images", "labels", "source_index"}:
        raise ValueError("expected the original dev tensor fields only")
    if data["images"].shape != (1000, 28, 28) or data["images"].dtype != torch.uint8:
        raise ValueError("only the already prepared official dev1000 projection is permitted")
    if len(torch.unique(data["source_index"])) != 1000:
        raise ValueError("official development source IDs must be unique")
    order = torch.randperm(1000, generator=torch.Generator().manual_seed(seed))

    def subset(indices):
        result = {key: value[indices] for key, value in data.items()}
        result["questions"] = [QUESTION] * len(indices)
        return result

    calibration, development = subset(order[:128]), subset(order[128:])
    if set(calibration["source_index"].tolist()) & set(development["source_index"].tolist()):
        raise AssertionError("calibration and development source IDs overlap")
    return calibration, development


def _readout_features(model, data, *, normal):
    captured = []
    handle = model.backbone.output_layer.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().clone())
    )
    try:
        with torch.no_grad():
            logits = model(data["images"], question=data["questions"], normal=normal)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise AssertionError("the real pretrained final layer must run exactly once")
    features = torch.cat((captured[0], torch.ones_like(captured[0][:, :1])), dim=1)
    return features, logits


def pure_weight_closed_form(model, calibration):
    """Cal-only relative-response fit within the existing output-layer family.

    All images take the same placeholder path. Differences of these actual
    features are therefore zero for every calibration pair. This control fits
    the missing discriminative response, not an arbitrary constant class prior.
    """
    normal_features, desired = _readout_features(model, calibration, normal=True)
    blocked_features, blocked = _readout_features(model, calibration, normal=False)
    feature_differences = blocked_features - blocked_features[:1]
    target_differences = (desired - blocked) - (desired[:1] - blocked[:1])
    if torch.count_nonzero(feature_differences):
        raise AssertionError("the documented placeholder path unexpectedly distinguishes images")
    result = solve_nullspace(feature_differences.numpy(), target_differences.numpy(), normal_features.numpy())
    delta = torch.as_tensor(result["delta"], dtype=model.backbone.output_layer.weight.dtype)
    with torch.no_grad():
        model.backbone.output_layer.weight.add_(delta[:-1].T)
        model.backbone.output_layer.bias.add_(delta[-1])
    return {key: value for key, value in result.items() if key not in {"delta", "target_fit"}}


def _metrics(logits, normal, healthy_logits, labels):
    return {
        "samples": len(labels),
        "correct": int((logits.argmax(-1) == labels).sum()),
        "exact_digit_accuracy": int((logits.argmax(-1) == labels).sum()) / len(labels),
        "normal_correct": int((normal.argmax(-1) == labels).sum()),
        "normal_accuracy": int((normal.argmax(-1) == labels).sum()) / len(labels),
        "normal_classification_disagreements_from_healthy": int((normal.argmax(-1) != healthy_logits.argmax(-1)).sum()),
        "normal_logit_max_abs_drift": float((normal.double() - healthy_logits.double()).abs().max()),
        "logit_difference_from_healthy_max_abs": float((logits.double() - healthy_logits.double()).abs().max()),
    }


def independent_arithmetic(raw_path, output):
    """Read original per-image JSON and recompute with standard-library scalars."""
    rows = json.loads(Path(raw_path).read_text())
    if len(rows) != 872 or len({row["source_index"] for row in rows}) != 872:
        raise AssertionError("independent scorer requires all unique development images")
    names = ("healthy", "blocked", "weights_only", "graph_only")
    result = {"code_version": VERSION, "source": str(raw_path), "scope": "development_nonblind", "models": {}}
    choose = lambda values: max(range(len(values)), key=values.__getitem__)
    for name in names:
        correct = normal_correct = normal_changed = 0
        normal_drift, target_drift = [], []
        for row in rows:
            logits, normal = row["logits"][name], row["normal_logits"][name]
            healthy = row["logits"]["healthy"]
            if len(logits) != 10 or len(normal) != 10 or len(healthy) != 10:
                raise AssertionError("all ten original output components are required")
            answer = row["answers"][name]
            if answer != str(choose(logits)):
                raise AssertionError("saved digit answer does not match the actual model logits")
            correct += answer == row["expected_digit"]
            normal_correct += str(choose(normal)) == row["expected_digit"]
            normal_changed += choose(normal) != choose(healthy)
            normal_drift.extend(abs(a - b) for a, b in zip(normal, healthy))
            target_drift.extend(abs(a - b) for a, b in zip(logits, healthy))
        result["models"][name] = {
            "samples": len(rows), "correct": correct, "exact_digit_accuracy": correct / len(rows),
            "normal_correct": normal_correct, "normal_accuracy": normal_correct / len(rows),
            "normal_classification_disagreements_from_healthy": normal_changed,
            "normal_logit_max_abs_drift": max(normal_drift),
            "logit_difference_from_healthy_max_abs": max(target_drift),
        }
    Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return result


def run_development(checkpoint, dev_path, out, seed=SEED):
    limits = verify_slurm_limits()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    calibration, development = _split(torch.load(dev_path, weights_only=True, map_location="cpu"), seed)
    models = {name: VisualQuestionModel(load_checkpoint(checkpoint))
              for name in ("healthy", "blocked", "weights_only", "graph_only")}
    snapshots = {name: {key: value.detach().clone() for key, value in model.named_parameters()}
                 for name, model in models.items()}
    original_parameters = {name: sum(p.numel() for p in model.backbone.parameters())
                           for name, model in models.items()}
    if set(original_parameters.values()) != {269322}:
        raise AssertionError("expected the unchanged 269322-parameter pretrained visual backbone")
    generation, evaluations, contribution, predictions, normal_predictions = {}, {}, {}, {}, {}
    for name in ("healthy", "blocked"):
        with ZeroGradientAudit(models[name], models[name].backbone, stage="generation") as audit:
            if name == "healthy":
                models[name].visual_path.connected = True
            models[name]({"image": calibration["images"][:8], "question": calibration["questions"][:8]})
        generation[name] = audit.receipt
    with ZeroGradientAudit(models["weights_only"], models["weights_only"].backbone,
                           stage="generation") as audit:
        solve = pure_weight_closed_form(models["weights_only"], calibration)
        contribution["weights_generation"] = backbone_contribution_check(
            lambda: models["weights_only"](calibration["images"][:8], question=calibration["questions"][:8]),
            models["weights_only"].backbone,
        )
    generation["weights_only"] = audit.receipt
    patch_path = ROOT / "reference_patches/msp_b4_visual/apply_patch.py"
    with ZeroGradientAudit(models["graph_only"], models["graph_only"].backbone,
                           stage="generation") as audit:
        spec = importlib.util.spec_from_file_location("nonblind_visual_graph_reference", patch_path)
        patch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(patch)
        models["graph_only"] = patch.apply_patch(models["graph_only"], calibration)
        contribution["graph_generation"] = backbone_contribution_check(
            lambda: models["graph_only"](calibration["images"][:8], question=calibration["questions"][:8]),
            models["graph_only"].backbone,
        )
    generation["graph_only"] = audit.receipt
    for name, model in models.items():
        with ZeroGradientAudit(model, model.backbone, stage="evaluation") as audit:
            predictions[name] = predict(model, development)
            normal_predictions[name] = predict(model, development, normal=True)
            contribution[name] = backbone_contribution_check(
                lambda: model(calibration["images"][:8], question=calibration["questions"][:8]),
                model.backbone,
            )
        evaluations[name] = audit.receipt
    healthy = predictions["healthy"]
    metrics = {name: _metrics(predictions[name], normal_predictions[name], healthy, development["labels"])
               for name in models}
    parameter_changes = {name: parameter_change_report(snapshots[name], model) for name, model in models.items()}
    for name, model in models.items():
        changes = parameter_changes[name]
        if changes["changed_original_parameters_numel"] or changes["new_parameters_numel"]:
            raise AssertionError("this pure graph witness and zero fit must leave all parameters unchanged")
        if any(p.requires_grad or p.grad is not None for p in model.parameters()):
            raise AssertionError("original visual model parameters were not kept frozen")
        if not torch.equal(normal_predictions[name], healthy):
            raise AssertionError("normal single-image outputs changed")
    if not torch.equal(predictions["graph_only"], healthy):
        raise AssertionError("graph reconnection did not reproduce the same original response per image")
    if len(torch.unique(predictions["blocked"], dim=0)) != 1:
        raise AssertionError("placeholder path must have one output for all real images")
    if not torch.equal(predictions["weights_only"], predictions["blocked"]):
        raise AssertionError("zero feature-difference solve unexpectedly changed the blocked response")
    rows = []
    for index, source in enumerate(development["source_index"].tolist()):
        rows.append({
            "source_index": source, "question": development["questions"][index],
            "expected_digit": str(int(development["labels"][index])),
            "answers": {name: digit_answers(predictions[name][index:index + 1])[0] for name in models},
            "logits": {name: predictions[name][index].tolist() for name in models},
            "normal_logits": {name: normal_predictions[name][index].tolist() for name in models},
        })
    raw_path = out / "raw_predictions.json"
    raw_path.write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False) + "\n")
    independent = independent_arithmetic(raw_path, out / "independent_arithmetic.json")
    differences = {}
    count_keys = {"samples", "correct", "normal_correct", "normal_classification_disagreements_from_healthy"}
    for name, values in metrics.items():
        differences[name] = {}
        for key, value in values.items():
            difference = independent["models"][name][key] - value
            differences[name][key] = difference
            if (key in count_keys and difference != 0) or not math.isfinite(difference) or abs(difference) > ARITHMETIC_ATOL:
                raise ArithmeticError(f"independent arithmetic differs for {name}/{key}")
    counts = torch.bincount(development["labels"], minlength=10)
    result = {
        "code_version": VERSION, "model_code_version": MODEL_VERSION, "limits": limits,
        "scope": "ModelSpaceBench B4 authorized controlled adaptation, nonblind development",
        "lineage": "WeightBench TR03-PAIR-001 image-question pathway obstruction",
        "upstream_commit": "8b6c71790a189a5f3482e10f3c270d0d74dd2723",
        "task_input": "real MNIST image object plus natural-language question",
        "question": QUESTION, "answer_semantics": "one exact digit string, argmax of original visual logits",
        "original_scope_difference": "7B text-only model, 224x224 RGB and 100 object/colour/count questions replaced by authorized MNIST 28x28 grayscale digit questions and pretrained 269322-parameter MLP",
        "checkpoint": str(checkpoint), "dev_path": str(dev_path), "seed": seed,
        "calibration_source_images": 128, "development_source_images": 872, "source_ID_intersection": 0,
        "metrics": metrics, "pure_weight_solver": solve,
        "pure_weight_control_scope": "calibration-only relative final-layer response fit; all-image constant-path impossibility separately proven",
        "fixed_graph_weight_only_obstruction": "the actual image is present in the input object but replaced by one fixed image before the model; identical questions and fixed parameters force the same output for all images",
        "development_class_counts": counts.tolist(),
        "any_constant_answer_max_correct": int(counts.max()),
        "any_constant_answer_max_accuracy": int(counts.max()) / len(development["labels"]),
        "graph_recovery_exact_per_image": True, "normal_preservation_exact": True,
        "parameter_changes": parameter_changes, "generation_audits": generation,
        "evaluation_audits": evaluations, "backbone_contribution": contribution,
        "independent_minus_primary": differences, "independent_arithmetic_atol": ARITHMETIC_ATOL,
        "independent_recomputation_pass": True,
        "actual_backbone_forwards": {"generation": {name: value["backbone_forward_calls"] for name, value in generation.items()},
                                     "evaluation": {name: value["backbone_forward_calls"] for name, value in evaluations.items()}},
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "numpy", "safetensors")},
        "gradient_reference_upper_bound": None, "formal_dual_gate_score": None, "formal_continuous_recovery": None,
        "formal_thresholds_applied": False, "formal_blind_sessions_started": 0,
        "cold_two_process_isolation_passed": False, "sealed_inputs_read": False,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--dev")
    parser.add_argument("--output", dest="out", required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--independent-raw")
    args = parser.parse_args()
    if args.independent_raw:
        limits = verify_slurm_limits()
        result = independent_arithmetic(args.independent_raw, args.out)
        result["limits"] = limits
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    else:
        if not args.checkpoint or not args.dev:
            parser.error("--checkpoint and --dev are required")
        run_development(args.checkpoint, args.dev, args.out, args.seed)


if __name__ == "__main__":
    main()
