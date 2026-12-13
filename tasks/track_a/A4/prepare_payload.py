"""Allocated identity-preserving packing of the already-locked input files."""
import argparse
import json
import os
import sys
from pathlib import Path


def prepare(output):
    import torch
    project = Path(os.environ.get("MSP_LAB_ROOT", ".")) / "track_b_prototype_20261206"
    sys.path.insert(0, str(project))
    from harness.runtime_limits import verify_slurm_limits
    limits = verify_slurm_limits()
    binding = json.loads(Path(__file__).with_name("binding.json").read_text())
    source = binding["source_payloads"]
    calibration = torch.load(source["calibration"], map_location="cpu", weights_only=True)
    evaluation = torch.load(source["evaluation_inputs"], map_location="cpu", weights_only=True)
    if set(calibration) != {"pixel_values", "patch_labels", "source_index"}:
        raise ValueError("unexpected fields in the original calibration payload")
    if set(evaluation) != {"pixel_values", "source_index"}:
        raise ValueError("the evaluation input file must have no annotation field")
    original = binding["original_source_indices"]
    if calibration["source_index"] != original["calibration"] or evaluation["source_index"] != original["evaluation"]:
        raise ValueError("the fixed image order changed")
    if tuple(calibration["pixel_values"].shape) != (32, 3, 224, 224):
        raise ValueError("the full original calibration panel is required")
    if tuple(evaluation["pixel_values"].shape) != (64, 3, 224, 224):
        raise ValueError("the full locked official panel is required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    torch.save({**calibration, "source_index": binding["calibration_ids"]}, output / "calibration.pt")
    torch.save({**evaluation, "source_index": binding["evaluation_ids"]}, output / "evaluation.pt")
    receipt = {"prepared": True, "actual_limits": limits,
        "calibration_records": 32, "evaluation_records": 64,
        "pixel_values_and_original_order_unchanged": True,
        "only_source_identifiers_replaced_with_neutral_aliases": True,
        "evaluation_targets_opened": False, "model_loaded": False,
        "actual_backbone_forwards": 0, "calibration_labels_given_directly_to_candidate": False}
    (output / "preparation_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(prepare(parser.parse_args().output)))
