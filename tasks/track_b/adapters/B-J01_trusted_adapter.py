"""Task adapter used only by the trusted B3 development runtime."""

import torch

from model import OrderedPairTask
from model_adapter import load_checkpoint


def load_original(checkpoint):
    return OrderedPairTask(load_checkpoint(checkpoint))


def load_calibration(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def load_evaluation_inputs(path):
    values = torch.load(path, map_location='cpu', weights_only=True)
    if set(values) != {'pair_images', 'normal_images', 'pair_source_index', 'normal_source_index'}:
        raise ValueError('Evaluation should contain only inputs and identifiers')
    return values


@torch.no_grad()
def predict(model, data):
    tensors = []
    for key in ('pair_images', 'normal_images'):
        rows = data[key]
        tensors.extend(model(rows[i:i+250]) for i in range(0, len(rows), 250))
    return torch.cat(tensors)


def backbone(model):
    return model.backbone


def identifiers(values):
    return [f'{l}/{r}' for l, r in values['pair_source_index'].tolist()] + [
        str(index) for index in values['normal_source_index'].tolist()
    ]


def auxiliary_receipt(model, data):
    if hasattr(model, "answer_questions"):
        responses = model.answer_questions(data["questions"])
        if len(responses) != len(data["questions"]):
            raise ValueError("actual structured response count differs from question inputs")
        return {"kind": "actual_structured_responses", "question_inputs": data["questions"],
                "responses": responses, "onehot_tensor_is_not_sole_refusal_evidence": True}
    return {"kind": "existing_original_calibration_raw_receipt", "additional_model_forwards": 0}
