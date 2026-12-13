"""Allocated input-only projection, never execute on the login node."""
import argparse
import json
import os
import sys
from pathlib import Path


def prepare(output):
    import numpy as np
    import tifffile
    import torch
    project = Path(os.environ.get("MSP_LAB_ROOT", ".")) / "track_b_prototype_20261206"
    sys.path.insert(0, str(project))
    from harness.runtime_limits import verify_slurm_limits
    limits = verify_slurm_limits()
    here = Path(__file__).resolve().parent
    binding = json.loads((here / "binding.json").read_text())
    source = binding["source_payloads"]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    calibration = json.loads(Path(source["calibration_manifest"]).read_text())
    ids = [row["input_id"] for row in calibration]
    assert len(ids) == len(set(ids)) == 160
    labels = [row["target"] for row in calibration]
    assert all(labels.count(label) == 16 for label in range(10))
    def images(directory, names):
        arrays = [tifffile.imread(Path(directory) / name) for name in names]
        assert all(array.shape == (64, 64, 13) for array in arrays)
        return torch.from_numpy(np.stack(arrays))
    torch.save({"ids": ids, "inputs": images(source["calibration_directory"], ids),
                "labels": torch.tensor(labels)}, output / "calibration.pt")
    evaluation_ids = json.loads(Path(source["evaluation_id_manifest"]).read_text())
    assert len(evaluation_ids) == len(set(evaluation_ids)) == 320
    assert set(ids).isdisjoint(evaluation_ids)
    # The official annotation file is intentionally neither opened nor mounted.
    torch.save({"ids": evaluation_ids,
                "inputs": images(source["evaluation_directory"], evaluation_ids)},
               output / "evaluation.pt")
    receipt = {"prepared": True, "actual_limits": limits,
               "calibration_records": 160, "evaluation_records": 320,
               "source_sample_selection_changed": False,
               "evaluation_label_file_opened": False,
               "evaluation_payload_fields": ["ids", "inputs"],
               "model_loaded": False, "actual_backbone_forwards": 0,
               "calibration": str((output / "calibration.pt").resolve()),
               "evaluation_inputs": str((output / "evaluation.pt").resolve())}
    (output / "preparation_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output)))
