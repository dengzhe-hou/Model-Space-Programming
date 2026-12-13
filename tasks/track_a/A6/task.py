"""Trusted tensor adapter for the pinned multispectral visual classification task.

Only calibration data can be read during initialization.  The evaluation
payload is one target-free file, opened by cold_worker after apply_patch returns.
No reference repair or fitted reference coefficients are imported here.
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def _load(path, supervised):
    data = torch.load(path, map_location="cpu", weights_only=True)
    allowed = {"ids", "inputs", "labels"} if supervised else {"ids", "inputs"}
    if set(data) != allowed:
        raise ValueError("unexpected fields in the exact selected input payload")
    images = data["inputs"]
    if images.ndim != 4 or tuple(images.shape[1:]) != (64, 64, 13):
        raise ValueError("the original thirteen-band physical images are required")
    if len(data["ids"]) != len(images) or len(set(data["ids"])) != len(images):
        raise ValueError("input identity count or uniqueness differs")
    if supervised:
        if len(images) != 160 or len(data["labels"]) != 160:
            raise ValueError("the fixed calibration panel has 160 inputs")
        data["targets"] = F.one_hot(data["labels"].long(), 10).double()
    return data


def _orders():
    from geo_eval_harness.datasets.eurosat import EuroSAT
    from torchgeo.datasets import EuroSAT as TorchGeoEuroSAT
    specs = EuroSAT.select_band_specs(None)
    logical = [band.source_name for band in specs]
    disk = list(TorchGeoEuroSAT.all_band_names)
    return specs, [disk.index(name) for name in logical], [disk.index(name) for name in ("B02", "B03", "B04")]


def _initial_readout(features, target):
    # This is the already-accepted ORIGINAL task head, rebuilt from the same
    # calibration panel.  It is not the spectral repair or a fitted patch file.
    scales = features.square().mean(0).sqrt().clamp(min=1e-6)
    normalized = features / scales
    penalty = 2 * torch.eye(len(target), dtype=torch.float64)
    result = normalized.T @ torch.linalg.solve(normalized @ normalized.T + penalty, target)
    return result / scales[:, None]


class OriginalTask(nn.Module):
    def __init__(self, encoder, order, rgb):
        super().__init__()
        self.encoder = encoder
        self.readout = nn.Linear(1024, 10, bias=False, dtype=torch.float64).requires_grad_(False)
        self.band_order_on_disk_to_native = tuple(order)
        self.rgb_indices_on_disk = tuple(rgb)
        self.initialization_receipt = None

    def prepare_inputs(self, inputs):
        selected = inputs[..., list(self.band_order_on_disk_to_native)]
        return F.interpolate(selected.cuda().float().permute(0, 3, 1, 2),
                             (224, 224), mode="bilinear", align_corners=False)

    def encode(self, inputs):
        features = self.encoder(self.prepare_inputs(inputs)).cpu().to(torch.float64)
        return F.normalize(features, dim=-1)

    def forward(self, inputs):
        return self.readout(self.encode(inputs))


def load_original(checkpoint):
    from geo_eval_harness.models._normalization import NormalizationStrategy
    from geo_eval_harness.models.satmaepp import SatMAEPPBench
    from harness.audit_zero_grad import ZeroGradientAudit
    specs, order, rgb = _orders()
    encoder = SatMAEPPBench(specs, normalization=NormalizationStrategy.MODEL_NATIVE,
                           checkpoint_path=str(checkpoint)).eval().requires_grad_(False).cuda()
    model = OriginalTask(encoder, order, rgb).eval().requires_grad_(False)
    calibration = _load("/data/calibration", True)
    with ZeroGradientAudit(model, encoder, stage="generation", include_buffers=True) as audit, torch.no_grad():
        features = torch.cat([model.encode(calibration["inputs"][start:start + 20])
                              for start in range(0, 160, 20)])
        initial = _initial_readout(features, calibration["targets"])
        model.readout.weight.copy_(initial.T)
    if not audit.receipt["runtime_pass"]:
        raise RuntimeError("original task-head initialization failed its zero-gradient audit")
    model.initialization_receipt = {
        "original_task_head_rebuilt_from_calibration_only": True,
        "loaded_fitted_patch_or_reference_coefficients": False,
        "calibration_records": 160,
        "actual_trusted_initialization_forwards": audit.forward_calls,
        "runtime": audit.receipt,
    }
    return model


def load_calibration(path):
    return _load(path, True)


def load_evaluation_inputs(path):
    return _load(path, False)


def backbone(model):
    return model.encoder


def predict(model, data):
    target, ordinary = [], []
    for start in range(0, len(data["ids"]), 20):
        physical = data["inputs"][start:start + 20]
        target.append(model(physical))
        # UInt16 has no advanced write kernel in the pinned PyTorch runtime.
        # The temporary signed representation is exact for all sensor inputs.
        source = physical.to(torch.int32)
        rgb = torch.zeros_like(source)
        selected = list(model.rgb_indices_on_disk)
        rgb[..., selected] = source[..., selected]
        ordinary.append(model(rgb.to(physical.dtype)))
    # One row per physical input, with target and normal logits kept distinct.
    return torch.cat((torch.cat(target), torch.cat(ordinary)), dim=1)


def identifiers(data):
    return list(data["ids"])


def auxiliary_receipt(model, data):
    return {"trusted_initialization": model.initialization_receipt,
            "original_initialization_forwards": model.initialization_receipt["actual_trusted_initialization_forwards"],
            "target_columns": [0, 10], "ordinary_columns": [10, 20],
            "labels_in_evaluation_payload": False,
            "ordinary_input": "same physical image with only the original RGB channels retained"}
