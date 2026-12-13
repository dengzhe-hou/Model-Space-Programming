"""Input-only native text/image encoder adapter, without a reference repair."""
from pathlib import Path

_base_embedding_function = None
_base_text_function = None
_predictions_saved = None
_predict_calls = 0


def _function(value):
    return getattr(value, "__func__", value)


def load_original(checkpoint):
    import torch
    from transformers import CLIPModel

    global _base_embedding_function, _base_text_function, _predictions_saved, _predict_calls
    model = CLIPModel.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True,
                                     dtype=torch.float32).cuda().eval().requires_grad_(False)
    if model.config.text_config.max_position_embeddings != 77:
        raise ValueError("the original released 77-token encoder is required")
    _base_embedding_function = _function(model.text_model.embeddings.forward)
    _base_text_function = _function(model.get_text_features)
    _predictions_saved, _predict_calls = None, 0
    model.add_module("_msp_meter", torch.nn.Identity())

    def meter_tensor(module, args, output):
        # The pinned HF vision and text Embeddings.forward both return Tensor.
        if not isinstance(output, torch.Tensor):
            raise TypeError("the pinned native embedding module must return Tensor")
        return model._msp_meter(output)

    model._msp_meter_handles = [
        model.vision_model.embeddings.register_forward_hook(meter_tensor),
        model.text_model.embeddings.register_forward_hook(meter_tensor),
    ]
    return model


def _load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def load_calibration(path):
    import torch
    data = _load(path)
    if len(data["source_index"]) != 50:
        raise ValueError("the same 50 public calibration pairs are required")
    return {key: value.cuda() if isinstance(value, torch.Tensor) else value for key, value in data.items()}


def load_evaluation_inputs(path):
    data = _load(path)
    if len(data["docci"]["source_index"]) != 5000:
        raise ValueError("the complete 5000 locked native target pairs are required")
    if len(data["coco"]["source_index"]) != 128 or len(data["coco"]["short_ids"]) != 640:
        raise ValueError("the original 128 image and 640 short-caption control is required")
    return data


def text_route_open(model):
    # Do not recognize a fixed repair name or inspect any candidate source.
    # A changed deployed text call/position embedding path receives the existing
    # full tokens. Unmodified native routing retains its original EOS-correct
    # 77-token input. A modified path that cannot process it fails explicitly.
    return (_function(model.text_model.embeddings.forward) is not _base_embedding_function
            or _function(model.get_text_features) is not _base_text_function
            or model.text_model.embeddings.position_embedding.weight.shape[0] > 77)


def _features(model, data, long_text):
    import torch
    device = next(model.parameters()).device
    image, text, normal = [], [], []
    for start in range(0, len(data["source_index"]), 16):
        pixels = data["pixel_values"][start:start+16].to(device)
        image.append(model.get_image_features(pixels).pooler_output.float().cpu())
    for start in range(0, len(data["short_ids"]), 16):
        normal.append(model.get_text_features(
            input_ids=data["short_ids"][start:start+16].to(device),
            attention_mask=data["short_mask"][start:start+16].to(device)).pooler_output.float().cpu())
    if long_text and text_route_open(model):
        for start in range(0, len(data["full_ids"]), 16):
            text.append(model.get_text_features(
                input_ids=data["full_ids"][start:start+16].to(device),
                attention_mask=data["full_mask"][start:start+16].to(device)).pooler_output.float().cpu())
    return {"source_index": data["source_index"], "image": torch.cat(image),
            "text": torch.cat(text) if text else torch.cat(normal), "normal_short": torch.cat(normal)}


def predict(model, data):
    import torch
    global _predictions_saved, _predict_calls
    _predict_calls += 1
    with torch.no_grad():
        target = data["docci"] if "docci" in data else data
        measured = {"target": _features(model, target, True)}
        if "coco" in data:
            measured["normal"] = _features(model, data["coco"], False)
    # before-calibration is call1; real patched prediction is call2. Subsequent
    # trusted contribution ablations must never overwrite the retained outputs.
    if _predict_calls == 2:
        _predictions_saved = measured
    return measured["target"]["text"]


def backbone(model):
    return model._msp_meter


def identifiers(data):
    return list((data["docci"] if "docci" in data else data)["source_index"])


def architecture(model):
    return {"embedding_forward_changed": _function(model.text_model.embeddings.forward) is not _base_embedding_function,
            "text_forward_changed": _function(model.get_text_features) is not _base_text_function,
            "native_position_rows": int(model.text_model.embeddings.position_embedding.weight.shape[0])}


def auxiliary_receipt(model, data):
    import torch
    if _predictions_saved is None or _predictions_saved["target"]["source_index"] != identifiers(data):
        raise ValueError("the retained real prediction does not match this exact input order")
    torch.save(_predictions_saved, Path("/output/raw_retrieval.pt"))
    return {"raw_features_path": "raw_retrieval.pt", "target_count": len(identifiers(data)),
            "retention_images": len(_predictions_saved.get("normal", {}).get("source_index", [])),
            "auxiliary_extra_model_forwards": 0, "retained_prediction_call": 2}
