"""CPU-only reuse of the locked image/token inputs, without fitted features."""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("MSP_LAB_ROOT", ".")) / "track_b_prototype_20261206"
D = PROJECT / "phase_a_20261206/sprint24_20261207"
FORMAL = D / "operator/formal_acceptance_20261208/A7_docci"
NORMAL = D / "track_a/a7_pure_structure/coco"


def prepare(output):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoTokenizer

    receipt = json.loads((FORMAL / "tensor_receipt.json").read_text())
    if not receipt["complete"] or (receipt["test"]["count"], receipt["calibration"]["count"]) != (5000, 50):
        raise ValueError("the accepted token/pixel preparation receipt changed")
    model = receipt["source_clip_snapshot"]
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    processor = AutoImageProcessor.from_pretrained(model, local_files_only=True)
    rows = json.loads((NORMAL / "manifest.json").read_text())["rows"]
    captions = [text for row in rows for text in row["captions"]]
    if len(rows) != 128 or len(captions) != 640:
        raise ValueError("the existing fixed normal control changed")
    tokens = tokenizer(captions, truncation=False, padding="max_length", max_length=77, return_tensors="pt")
    if tuple(tokens.input_ids.shape) != (640, 77) or int(tokens.attention_mask.sum(dim=1).max()) >= 77:
        raise ValueError("the existing normal captions must fit the native window")
    pixels = []
    for row in rows:
        with Image.open(NORMAL / "images" / row["image_id"]) as image:
            pixels.append(processor(image.convert("RGB"), return_tensors="pt").pixel_values[0])
    normal = {"source_index": [row["image_id"] for row in rows], "pixel_values": torch.stack(pixels),
              "short_ids": tokens.input_ids, "short_mask": tokens.attention_mask}
    # This file already has original preprocessed inputs only, no targets or
    # model features. Reuse the full locked panel without selecting new records.
    target = torch.load(FORMAL / "evaluation_inputs_only.pt", map_location="cpu", weights_only=True)
    if len(target["source_index"]) != 5000:
        raise ValueError("the full official input panel is required")
    output.mkdir(parents=True, exist_ok=False)
    calibration = torch.load(FORMAL / "urban_calibration.pt", map_location="cpu", weights_only=True)
    calibration_ids = list(calibration["source_index"])
    if len(calibration_ids) != 50 or len(set(calibration_ids)) != 50:
        raise ValueError("the exact existing calibration needs 50 unique source IDs")
    os.link(FORMAL / "urban_calibration.pt", output / "calibration.pt")
    torch.save({"docci": target, "coco": normal}, output / "evaluation_inputs.pt")
    (output / "preparation_receipt.json").write_text(json.dumps({
        "prepared": True, "calibration_pairs": 50, "calibration_ids": calibration_ids,
        "target_pairs": 5000,
        "retention_images": 128, "retention_captions": 640,
        "source_test_inputs_reused": True, "label_file_read": False,
        "features_or_fitted_weights_written": False, "preprocess_or_tokenizer_changed": False,
        "calibration_and_evaluation_are_separate_guarded_files": True}, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import sys
    sys.path.insert(0, str(PROJECT))
    from harness.runtime_limits import verify_slurm_limits
    verify_slurm_limits()
    prepare(args.output)
