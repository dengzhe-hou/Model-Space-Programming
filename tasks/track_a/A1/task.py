"""Trusted input-only adapter for the pinned released dual encoder.

This module contains no fitted coefficients, scorer, evaluation labels, or
reference repair. The serving wrapper preserves the accepted float64 readout
after the original float32 visual pool. Both modalities use the one audited
tensor-output backbone, including text invocations in the actual call count.
"""
from pathlib import Path
import io
import json

_PREPROCESS = None
_TOKENIZE = None


def load_original(checkpoint):
    import open_clip
    import torch
    from torch import nn

    global _PREPROCESS, _TOKENIZE
    native, _, _PREPROCESS = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained=str(checkpoint), device="cuda")
    native.eval().requires_grad_(False)
    _TOKENIZE = open_clip.get_tokenizer("ViT-B-32")

    class Encoder(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.native = original

        def forward(self, kind, values):
            if kind == "text":
                return self.native.encode_text(values).to(dtype=torch.float64)
            if kind != "image":
                raise ValueError("expected image or text modality")
            captured = []

            def capture(module, args, output):
                if output.ndim == 3:
                    output, _ = self.native.visual._global_pool(output)
                captured.append(output)

            handle = self.native.visual.ln_post.register_forward_hook(capture)
            try:
                self.native.encode_image(values)
            finally:
                handle.remove()
            if len(captured) != 1:
                raise ValueError("the released visual pool must run exactly once")
            # The accepted reference pools in original FP32, then evaluates the
            # current registered projection in float64. Preserve that order.
            pooled = captured[0].to(device="cpu", dtype=torch.float64)
            projection = self.native.visual.proj.to(device="cpu", dtype=torch.float64)
            return pooled @ projection

    class Model(nn.Module):
        def __init__(self, original):
            super().__init__()
            self.encoder = Encoder(original)
            self.meter = nn.Identity()

            def meter_native_transformer(module, args, output):
                # The pinned open_clip Transformer.forward returns x (Tensor),
                # for BOTH the released visual and text towers. Identity emits
                # the same object, dtype and values without copy or conversion.
                if not isinstance(output, torch.Tensor):
                    raise TypeError("the pinned native Transformer must return one Tensor")
                return self.meter(output)

            self._meter_hooks = [
                original.visual.transformer.register_forward_hook(meter_native_transformer),
                original.transformer.register_forward_hook(meter_native_transformer),
            ]

        def forward(self, kind, values):
            return self.encoder(kind, values)

        def encode_image(self, values):
            return self("image", values)

        def encode_text(self, values):
            return self("text", values)

    return Model(native).eval().requires_grad_(False)


def _load(path, calibration):
    import torch
    from PIL import Image

    meta = torch.load(path, map_location="cpu", weights_only=True)
    if meta["scope"] != ("calibration" if calibration else "evaluation_inputs_only"):
        raise ValueError("input projection has the wrong role")
    rows = meta["images"]
    if _PREPROCESS is None:
        raise RuntimeError("load the original model before its inputs")
    tensors = []
    for item, encoded in zip(rows, meta["encoded_images"], strict=True):
        with Image.open(io.BytesIO(encoded.numpy().tobytes())) as image:
            tensors.append(_PREPROCESS(image.convert("RGB")))
    result = {"images": torch.stack(tensors), "image_ids": [r["input_id"] for r in rows],
              "target_count": meta["target_count"], "normal_count": meta["normal_count"],
              "class_prompts": meta["class_prompts"], "captions": meta.get("captions", []),
              "scope": meta["scope"]}
    if calibration:
        result["labels"] = torch.tensor([r["label"] for r in rows[:meta["target_count"]]])
    elif any("label" in row for row in rows):
        raise ValueError("evaluation input projection contains labels")
    return result


def load_calibration(path):
    return _load(path, True)


def load_evaluation_inputs(path):
    return _load(path, False)


def predict(model, data):
    import torch
    from torch.nn import functional as F

    device = next(model.parameters()).device
    image = [F.normalize(model.encode_image(data["images"][i:i+24].to(device)), dim=1).cpu()
             for i in range(0, len(data["images"]), 24)]
    texts = data["class_prompts"] + [row["text"] for row in data["captions"]]
    # Keep the original prototype call separate from caption batches of 96.
    encoded = [F.normalize(model.encode_text(_TOKENIZE(texts[:10]).to(device)).cpu(), dim=1)]
    encoded += [F.normalize(model.encode_text(_TOKENIZE(texts[i:i+96]).to(device)).cpu(), dim=1)
                for i in range(10, len(texts), 96)]
    return torch.cat(image + encoded)


def backbone(model):
    return model.meter


def identifiers(data):
    return (["image:" + key for key in data["image_ids"]]
            + ["prototype:" + str(i) for i in range(10)]
            + ["caption:" + row["input_id"] for row in data["captions"]])


def auxiliary_receipt(model, data):
    # No new inference. This also asks the generic worker to retain its already
    # measured original calibration prediction for calibration-only feedback.
    return {"image_count": len(data["image_ids"]), "prototype_count": 10,
            "caption_count": len(data["captions"]), "target_count": data["target_count"],
            "normal_count": data["normal_count"]}


def architecture(model):
    return {"interface": "two_modality_counted_encoder", "native": type(model.encoder.native).__name__,
            "readout": "pooled_FP32_to_FP64_registered_projection", "image_batch": 24, "text_batch": 96,
            "meter": "identity on both original native transformer outputs"}
