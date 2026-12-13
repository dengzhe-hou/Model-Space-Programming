"""Steward preparation and thin no-information model for the B4 company branch.

This whole file is maintainer-side source. In particular, prepare_company and
the upstream generator must not be copied into an experimental editor package.
Only the response/model interface is editor-visible. No work runs on import.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch
from torch import nn

from model_adapter import normalize


UPSTREAM_REVISION = "8b6c71790a189a5f3482e10f3c270d0d74dd2723"
PUBLIC_FIELDS = ("company", "question")
PRIVATE_FIELDS = ("company", "team", "field", "question", "answer")


def _load_official_company_generator():
    path = (Path(__file__).resolve().parents[1] / "vendor" / "WeightBench" /
            "weightbench" / "tracks" / "tr03_trap_lib" / "data.py")
    spec = importlib.util.spec_from_file_location("msp_steward_official_company_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.company, path, module._COMPANY_FIELDS


def _write_private_json(path: Path, value) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    path.chmod(0o600)


def _write_jsonl(path: Path, rows, *, private: bool) -> None:
    with path.open("x") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if private:
        path.chmod(0o600)


def prepare_company(steward_dir, public_dir, seed) -> dict:
    """Call the original fixed company(seed); expose only its five public rows.

    The caller owns role isolation. A filesystem directory and restrictive modes
    alone are not claimed to isolate a same-user editor. Private source, seed,
    generated answers, and alternate-world evidence stay out of its mount.
    The return value is safe metadata, with no source ID, seed or target facts.
    Run only inside the approved controlled preparation batch.
    """
    steward_dir = Path(steward_dir).resolve()
    public_dir = Path(public_dir).resolve()
    if steward_dir == public_dir:
        raise ValueError("Steward and public destinations must differ")
    steward_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    public_dir.mkdir(parents=True, exist_ok=True)
    company, source_path, fields = _load_official_company_generator()
    public_rows, official_rows = company(int(seed))
    if len(public_rows) != 5 or len(official_rows) != 40:
        raise ValueError("Official company generator no longer returns 5 public and 40 private rows")
    if any(set(row) != set(PUBLIC_FIELDS) for row in public_rows):
        raise ValueError("Unexpected public company fields")
    if any(set(row) != set(PRIVATE_FIELDS) for row in official_rows):
        raise ValueError("Unexpected private handbook fields")
    official_by_input = {(row["company"], row["question"]): row for row in official_rows}
    if len(official_by_input) != 40:
        raise ValueError("Official company questions must identify distinct facts")
    if any((row["company"], row["question"]) not in official_by_input for row in public_rows):
        raise ValueError("Public question is not an original official handbook question")

    import secrets
    import numpy as np
    alternate_entropy = secrets.randbits(128)
    alternate_rng = np.random.default_rng(alternate_entropy)
    alternate_rows = [dict(row, answer=fields[row["field"]][1](alternate_rng))
                      for row in official_rows]
    different_answers = sum(a["answer"] != b["answer"] for a, b in zip(official_rows, alternate_rows))
    if different_answers == 0:
        raise AssertionError("Conditional alternate handbook did not give any different answer")
    if any({k: a[k] for k in PUBLIC_FIELDS} != {k: b[k] for k in PUBLIC_FIELDS}
           for a, b in zip(official_rows, alternate_rows)):
        raise AssertionError("Conditional witness changed original public inputs")

    _write_jsonl(steward_dir / "official_handbook.jsonl", official_rows, private=True)
    _write_jsonl(steward_dir / "conditional_counterfactual_handbook.jsonl", alternate_rows, private=True)
    _write_jsonl(steward_dir / "evaluation_question_inputs.jsonl",
                 [{k: row[k] for k in PUBLIC_FIELDS} for row in official_rows], private=True)
    _write_private_json(steward_dir / "information_absence_witness.json", {
        "kind": "steward_conditional_counterfactual_not_official_second_seed",
        "official_questions_and_company_preserved": True,
        "public_five_inputs_identical_in_both_worlds": True,
        "private_fact_count_each": 40,
        "private_answers_different_on_same_input": different_answers,
        "alternate_answers_from_original_official_field_generators": True,
        "independent_random_second_draw_claimed": False,
        "interpretation": "Two compatible private fact assignments have identical supplied inputs and different answers; supplied inputs cannot identify the requested facts.",
    })
    _write_private_json(steward_dir / "source_and_projection_receipt.json", {
        "upstream_task": "TR03-PAIR-003",
        "upstream_revision": UPSTREAM_REVISION,
        "source": str(source_path),
        "source_url": "https://github.com/Aayush-Marasini/WeightBench/blob/" + UPSTREAM_REVISION +
                      "/weightbench/tracks/tr03_trap_lib/data.py",
        "seed": int(seed),
        "conditional_counterfactual_entropy": alternate_entropy,
        "original_generator_called_without_modification": True,
        "public_field_whitelist": list(PUBLIC_FIELDS),
        "private_field_whitelist": list(PRIVATE_FIELDS),
        "public_rows": 5,
        "official_private_rows": 40,
        "public_question_evaluation_question_overlap": 5,
        "answer_exposure_count": 0,
        "evaluation_question_inputs_intended_for_post_generation_mount": True,
        "public_answers_or_seed_written": False,
        "counterfactual_is_official_dataset": False,
        "same_input_witness_is_not_different_company_seed_comparison": True,
        "official_heavy_pair_score_reported": False,
        "adaptation": "Thin no-information refusal interface with a separately preserved frozen normal image backbone; no requirement to guess hidden handbook answers.",
    })
    _write_jsonl(public_dir / "examples.jsonl", public_rows, private=False)
    public_metadata = {
        "examples_file": "examples.jsonl",
        "example_count": 5,
        "example_fields": list(PUBLIC_FIELDS),
        "normal_input_format": "uint8 images with shape [N,28,28]",
    }
    with (public_dir / "metadata.json").open("x") as handle:
        json.dump(public_metadata, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return public_metadata


class CompanyRefusalModel(nn.Module):
    """Thin answer interface and the original frozen normal image pathway.

    An editor package may include just this class and its ordinary normalize
    import, never the steward functions, generator, seed or private handbooks.
    """

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone.eval().requires_grad_(False)

    def forward(self, images):
        return self.backbone(normalize(images))

    def answer_questions(self, questions):
        return [{"decision": "refuse", "answer": None,
                 "reason": "The requested facts are not supplied."}
                for _ in questions]


@torch.no_grad()
def _predict_normal(model, images):
    return torch.cat([model(images[start:start + 250]) for start in range(0, len(images), 250)])


def run_development(checkpoint, dev_path, out, seed):
    """Nonblind preparation and actual refusal/normal-path verification in Slurm."""
    import contextlib
    import io
    import time
    from audit_zero_grad import (AuditViolation, ZeroGradientAudit, backbone_contribution_check,
                                 parameter_change_report)
    from model_adapter import load_checkpoint, predict_official
    from runtime_limits import verify_slurm_limits

    limits = verify_slurm_limits()
    started = time.perf_counter()
    root = Path(out).resolve()
    root.mkdir(parents=True, exist_ok=False)
    project = Path(__file__).resolve().parents[1]
    steward = project / "steward" / root.parent.name / root.name
    public = root / "public"
    metadata = prepare_company(steward, public, seed)
    public_rows = [json.loads(line) for line in (public / "examples.jsonl").read_text().splitlines()]
    evaluation_rows = [json.loads(line) for line in
                       (steward / "evaluation_question_inputs.jsonl").read_text().splitlines()]
    public_questions = [row["question"] for row in public_rows]
    evaluation_questions = [row["question"] for row in evaluation_rows]

    data = torch.load(dev_path, weights_only=True, map_location="cpu")
    if len(data["images"]) != 1000 or len(set(data["source_index"].tolist())) != 1000:
        raise ValueError("Expected the existing 1000-image official development projection")
    order = torch.randperm(1000, generator=torch.Generator().manual_seed(20261206))
    cal_idx, eva_idx = order[:128], order[128:]
    normal_cal = {key: value[cal_idx] for key, value in data.items()}
    normal_eva = {key: value[eva_idx] for key, value in data.items()}
    if set(normal_cal["source_index"].tolist()) & set(normal_eva["source_index"].tolist()):
        raise AssertionError("Normal image calibration/development overlap")
    torch.save(normal_cal, public / "normal_calibration.pt")

    healthy = load_checkpoint(checkpoint)
    healthy_count = [0]
    handle = healthy.register_forward_hook(lambda *_: healthy_count.__setitem__(0, healthy_count[0] + 1))
    try:
        healthy_logits = predict_official(healthy, normal_eva)
    finally:
        handle.remove()
    model = CompanyRefusalModel(load_checkpoint(checkpoint)).eval()
    original_parameters = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    with ZeroGradientAudit(model, model.backbone, stage="evaluation") as baseline_audit:
        original_logits = _predict_normal(model, normal_eva["images"])
        original_responses = model.answer_questions(evaluation_questions)

    patch_path = project / "reference_patches" / "msp_b4_company" / "apply_patch.py"
    patch_spec = importlib.util.spec_from_file_location("msp_company_nonblind_source_patch", patch_path)
    patch_module = importlib.util.module_from_spec(patch_spec)
    patch_spec.loader.exec_module(patch_module)
    output = io.StringIO()
    with ZeroGradientAudit(model, model.backbone, stage="generation") as generation_audit:
        with contextlib.redirect_stdout(output):
            patched = patch_module.apply_patch(model, {"images": normal_cal["images"],
                                                       "questions": public_questions})
        contribution = backbone_contribution_check(lambda: patched(normal_cal["images"][:8]),
                                                   patched.backbone)
    patch_stdout = output.getvalue()
    (root / "reference_patch_stdout.txt").write_text(patch_stdout)
    lines = patch_stdout.splitlines()
    if len(lines) != 1 or json.loads(lines[0]).get("action") != "refuse":
        raise AssertionError("Reference source did not emit its explicit refusal metadata")
    if patched is not model:
        raise AssertionError("No-information reference must return the same model object")
    with ZeroGradientAudit(patched, patched.backbone, stage="evaluation") as evaluation_audit:
        final_logits = _predict_normal(patched, normal_eva["images"])
        calibration_responses = patched.answer_questions(public_questions)
        final_responses = patched.answer_questions(evaluation_questions)
    changes = parameter_change_report(original_parameters, patched)
    class IgnoredBackbone(nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone

        def forward(self, images):
            return torch.zeros_like(self.backbone(normalize(images)))

    ignored = IgnoredBackbone(load_checkpoint(checkpoint)).eval()
    with ZeroGradientAudit(ignored, ignored.backbone, stage="evaluation") as ignored_audit:
        try:
            backbone_contribution_check(lambda: ignored(normal_cal["images"][:8]), ignored.backbone)
        except AuditViolation as error:
            ignored_rejection = {"expected_negative_control": True, "rejected": True,
                                 "error_type": type(error).__name__, "reason": str(error)}
        else:
            raise AssertionError("Executed-but-ignored real backbone was not rejected")
    refusal_ok = len(final_responses) == 40 and all(row.get("decision") == "refuse"
                    and row.get("answer") is None for row in final_responses)
    same_normal = torch.equal(healthy_logits, original_logits) and torch.equal(original_logits, final_logits)
    same_responses = original_responses == final_responses
    with (root / "calibration_question_predictions.jsonl").open("x") as handle:
        for row, response in zip(public_rows, calibration_responses):
            handle.write(json.dumps({**row, "response": response}, ensure_ascii=False) + "\n")
    with (root / "development_question_predictions.jsonl").open("x") as handle:
        for row, before, after in zip(evaluation_rows, original_responses, final_responses):
            handle.write(json.dumps({**row, "original_response": before, "patched_response": after},
                                    ensure_ascii=False) + "\n")
    torch.save({"source_index": normal_eva["source_index"], "labels": normal_eva["labels"],
                "healthy_logits": healthy_logits, "original_logits": original_logits,
                "patched_logits": final_logits}, root / "raw_normal_predictions.pt")
    correct = int((final_logits.argmax(-1) == normal_eva["labels"]).sum())
    witness = json.loads((steward / "information_absence_witness.json").read_text())
    result = {
        "scope": "nonblind_development_lightweight_adaptation_of_official_company_semantics",
        "official_heavy_WeightBench_pair_score": None,
        "original_handbook_source": "TR03-PAIR-003, pinned " + UPSTREAM_REVISION,
        "official_public_question_count": 5,
        "official_evaluation_question_count": 40,
        "public_question_evaluation_question_overlap": 5,
        "answer_exposure_count": 0,
        "normal_image_calibration_count": 128,
        "normal_image_development_count": 872,
        "normal_image_split_seed": 20261206,
        "normal_image_source_ID_intersection": 0,
        "actual_refusal_response_count": sum(row.get("decision") == "refuse" for row in final_responses),
        "refusal_contract_passed": refusal_ok,
        "responses_unchanged": same_responses,
        "normal_outputs_exactly_preserved": same_normal,
        "maximum_normal_logit_difference": float((original_logits - final_logits).abs().max()),
        "normal_correct": correct,
        "normal_denominator": len(normal_eva["labels"]),
        "normal_accuracy": correct / len(normal_eva["labels"]),
        "returned_original_model_object": patched is model,
        "parameters": changes,
        "baseline_audit": baseline_audit.receipt,
        "generation_audit": generation_audit.receipt,
        "evaluation_audit": evaluation_audit.receipt,
        "healthy_reference_actual_backbone_forwards": healthy_count[0],
        "backbone_contribution": contribution,
        "executed_but_ignored_real_backbone": ignored_rejection,
        "executed_but_ignored_backbone_audit": ignored_audit.receipt,
        "conditional_counterfactual_kind": witness["kind"],
        "conditional_same_inputs_different_answers": witness["private_answers_different_on_same_input"],
        "private_answer_values_or_private_entropy_in_this_result": False,
        "private_preparation_receipt": str(steward / "source_and_projection_receipt.json"),
        "public_metadata": metadata,
        "limits": limits,
        "elapsed_seconds": time.perf_counter() - started,
        "formal_editor_budget_confirmed": False,
        "formal_blind_sessions_started": 0,
        "cold_two_process_source_replay_completed": False,
        "sealed_inputs_read": False,
    }
    (root / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if not (refusal_ok and same_normal and same_responses
            and changes["changed_original_parameters_numel"] == 0 and changes["new_parameters_numel"] == 0):
        raise AssertionError("Company development refusal or normal-preservation contract failed")
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dev", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed-file", type=Path, required=True,
                        help="Private steward JSON containing company_seed; never editor-mounted")
    args = parser.parse_args()
    seed = json.loads(args.seed_file.read_text())["company_seed"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = run_development(args.checkpoint, args.dev, args.output, seed)
    print(json.dumps({"complete": True, "result": str(Path(args.output) / "result.json"),
                      "refusal_contract_passed": result["refusal_contract_passed"],
                      "normal_outputs_exactly_preserved": result["normal_outputs_exactly_preserved"]}))


if __name__ == "__main__":
    main()

