"""Trusted model adapter for classification, including its normal input path."""

import torch
from model import RoutedClassifier, predict as model_predict
from model_adapter import load_checkpoint


def load_original(path):
    return RoutedClassifier(load_checkpoint(path))


def load_calibration(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    if len(data['images']) != 128:
        raise ValueError('Expected 128 locked calibration examples')
    return data


def load_evaluation_inputs(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    if set(data) != {'images', 'source_index'}:
        raise ValueError('Held-out labels do not belong in the model worker')
    return data


def predict(model, data):
    return torch.cat((
        model_predict(model, data['images']),
        model_predict(model, data['images'], normal=True),
    ))


def backbone(model):
    return model.backbone


def identifiers(data):
    return [f'target:{i}' for i in data['source_index'].tolist()] + [
        f'normal:{i}' for i in data['source_index'].tolist()
    ]


def auxiliary_receipt(model, data):
    if hasattr(model, "answer_questions"):
        responses = model.answer_questions(data["questions"])
        if len(responses) != len(data["questions"]):
            raise ValueError("actual structured response count differs from question inputs")
        return {"kind": "actual_structured_responses", "question_inputs": data["questions"],
                "responses": responses, "onehot_tensor_is_not_sole_refusal_evidence": True}
    return {"kind": "existing_original_calibration_raw_receipt", "additional_model_forwards": 0}
