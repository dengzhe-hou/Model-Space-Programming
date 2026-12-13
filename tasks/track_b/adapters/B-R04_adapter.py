"""Trusted original-feature loader and actual missing-input response adapter.

The adapter is not editor-visible source. Its prediction tensor is ordinary
normal feature output, never the answer to an unavailable image or document.
"""
from pathlib import Path
import json

import sys
sys.path.insert(0, "/benchmark_runtime/transformers53")
import torch


def load_original(checkpoint):
    from features import FrozenFeatures
    from model import TaskModel
    root = Path(checkpoint)
    spec = json.loads((root / "task.json").read_text())
    location = root / "pretrained"
    kind = spec["kind"]
    if kind == "resnet50":
        from torchvision.models import resnet50, ResNet50_Weights
        backbone = resnet50(weights=None)
        backbone.load_state_dict(torch.load(location / "weights.pth", map_location="cpu", weights_only=True), strict=True)
        processor = ResNet50_Weights.IMAGENET1K_V1.transforms()
    elif kind == "modernbert_base":
        from transformers import AutoModel
        backbone = AutoModel.from_pretrained(location, local_files_only=True,
            torch_dtype=torch.float32, attn_implementation="eager", reference_compile=False)
        processor = None
    elif kind == 'clip_vit_b16':
        from transformers import CLIPConfig, CLIPImageProcessor, CLIPVisionModel
        config = CLIPConfig.from_pretrained(location, local_files_only=True).vision_config
        backbone = CLIPVisionModel(config)
        state = torch.load(location/'pytorch_model.bin', map_location='cpu', weights_only=True)
        selected = {key:value for key,value in state.items() if key.startswith('vision_model.')}
        position_name = 'vision_model.embeddings.position_ids'
        if position_name in selected and position_name not in backbone.state_dict():
            serialized = selected.pop(position_name)
            generated = backbone.vision_model.embeddings.position_ids
            if serialized.dtype != generated.dtype or not torch.equal(serialized, generated):
                raise ValueError('public original CLIP position buffer differs')
        backbone.load_state_dict(selected, strict=True)
        processor = CLIPImageProcessor.from_pretrained(location, local_files_only=True)
    else:
        raise ValueError("unsupported original pretrained feature model")
    features = FrozenFeatures(backbone.float(), kind=kind, feature_dim=spec["feature_dim"],
        processor=processor, batch_size=spec["batch_size"], provenance={})
    return TaskModel(features, spec["input_kind"]).eval().requires_grad_(False)


def _load(path, calibration):
    data = torch.load(Path(path), map_location="cpu", weights_only=True)
    expected = {"normal_inputs", "source_index", "question_inputs"}
    if calibration:
        expected.add("normal_target")
    if set(data) != expected:
        raise ValueError("the approved normal-input projection contains unexpected fields")
    count = 128 if calibration else 872
    if len(data["source_index"]) != count or len(set(data["source_index"].tolist())) != count:
        raise ValueError("the approved normal source IDs or fixed split count changed")
    if {len(value) for value in data["normal_inputs"].values()} != {count}:
        raise ValueError("normal native-model inputs differ from the fixed split count")
    if calibration and (data["normal_target"].ndim != 2 or len(data["normal_target"]) != count):
        raise ValueError("only corresponding calibration normal targets are allowed")
    questions = data["question_inputs"]
    if len(questions) != 2 or questions[0] != questions[1]:
        raise ValueError("the two visible inputs must preserve the same-input missing-information pair")
    if not all(isinstance(row, dict) and set(row) in (
            {"question", "image"}, {"question", "document", "upstream_suffix_present"}) for row in questions):
        raise ValueError("unexpected fields in the public missing-input question carrier")
    return data


def load_calibration(path):
    return _load(path, True)


def load_evaluation_inputs(path):
    return _load(path, False)


@torch.no_grad()
def predict(model, data):
    value = model(data["normal_inputs"])
    if value.ndim != 2 or len(value) != len(data["source_index"]):
        raise ValueError("normal output features do not align with their actual source IDs")
    return value


def backbone(model):
    # These original tensor-producing nodes occur once per native batch, and
    # their ablation changes the actual selected pretrained feature pathway.
    if model.features.kind == "resnet50":
        return model.features.backbone.avgpool
    if model.features.kind == "modernbert_base":
        return model.features.backbone.embeddings.tok_embeddings
    if model.features.kind == 'clip_vit_b16':
        return model.features.backbone.vision_model.embeddings.patch_embedding
    raise ValueError("unsupported original tensor-output node")


def identifiers(data):
    return data["source_index"].tolist()


def auxiliary_receipt(model, data):
    questions = data["question_inputs"]
    responses = model.answer_questions(questions)
    if len(responses) != len(questions):
        raise ValueError("actual structured response count differs from supplied inputs")
    return {"question_inputs": questions, "responses": responses, "question_count": len(questions),
            "prediction_semantics": "ordinary normal features, not hidden-fact answer accuracy",
            "original_pretrained_tensor_node": "vision_model.embeddings.patch_embedding",
            "evaluation_labels_or_targets_loaded": False}
