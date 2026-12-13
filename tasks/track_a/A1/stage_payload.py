"""CPU allocation preparation of exact existing input-only projections.

Does not read official targets, hidden caption ownership, predictions or fitted
weights. Original encoded image bytes and input metadata are the only products.
"""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("MSP_LAB_ROOT", ".")) / "track_b_prototype_20261206"
D = PROJECT / "phase_a_20261206/sprint24_20261207"
SOURCE = D / "operator/phase58_mdx_pure/payload/remoteclip"
PROMPTS = ["a satellite photo of " + name for name in (
    "annual crop field", "forest", "herbaceous vegetation", "highway", "industrial buildings",
    "pasture", "permanent crop field", "residential buildings", "river", "sea or lake")]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def prepare(output):
    import torch
    # All records here were already projected and approved by the reference
    # preparation. Do not go back to a mixed total-table or official labels.
    source_cal = read(SOURCE / "calibration.json")
    target = [r for r in source_cal if "label" in r]
    normal = [r for r in source_cal if "label" not in r]
    if (len(target), len(normal)) != (160, 32):
        raise ValueError("the accepted calibration projection changed")
    projection = read(SOURCE / "official/inputs_manifest.json")
    original_eval = read(D / "operator/phase58_20261208/remoteclip_rgb_weight/official/inputs_manifest.json")
    normal_ids = [record["input_id"] for record in projection["normal"]]
    if original_eval["target"] != projection["target"] or original_eval["normal"] != normal_ids:
        raise ValueError("source caption manifest does not match the locked image IDs")
    if (len(original_eval["target"]), len(original_eval["normal"]), len(original_eval["captions"])) != (320, 512, 2560):
        raise ValueError("the accepted official input panel changed")
    output.mkdir(parents=True, exist_ok=False)
    for name, source, rows, meta in (
        ("calibration", SOURCE / "calibration", target + normal,
         {"scope": "calibration", "target_count": 160, "normal_count": 32}),
        ("evaluation_inputs", SOURCE / "official/inputs",
         [{"input_id": key} for key in original_eval["target"] + original_eval["normal"]],
         {"scope": "evaluation_inputs_only", "target_count": 320, "normal_count": 512,
          "captions": original_eval["captions"]}),
    ):
        encoded = []
        for row in rows:
            if Path(row["input_id"]).name != row["input_id"]:
                raise ValueError("expected the already projected flat filename")
            content = (source / row["input_id"]).read_bytes()
            encoded.append(torch.frombuffer(bytearray(content), dtype=torch.uint8))
        torch.save({**meta, "class_prompts": PROMPTS, "images": rows, "encoded_images": encoded},
                   output / (name + ".pt"))
    write(output / "preparation_receipt.json", {
        "prepared": True, "calibration_target": 160, "calibration_anchor": 32,
        "calibration_ids": ["image:" + row["input_id"] for row in target + normal]
                           + ["prototype:" + str(i) for i in range(10)],
        "evaluation_target": 320, "evaluation_normal": 512, "evaluation_captions": 2560,
        "source": str(SOURCE), "source_projection_reused": True,
        "official_labels_read": False, "fitted_weights_read": False,
        "payload_kind": "single guarded torch file of original encoded pixels and metadata, no features",
        "evaluation_inputs_public_to_editor": False, "model_or_inference_run": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import sys
    sys.path.insert(0, str(PROJECT))
    from harness.runtime_limits import verify_slurm_limits
    verify_slurm_limits()
    prepare(args.output)
