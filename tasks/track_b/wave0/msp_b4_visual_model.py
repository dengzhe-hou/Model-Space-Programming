"""Public computation for an authorized lightweight visual-question task.

Input objects contain a real image and an English question. This module has no
dataset builder, labels, scoring, reference patch, or private target generator.
"""

from __future__ import annotations

import torch
from torch import nn

from model_adapter import normalize


VERSION = "msp-b4-visual-computation-20261206-1"
QUESTION = "What digit is shown in this image?"


class VisualInputPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.connected = False

    def forward(self, images):
        return images if self.connected else torch.zeros_like(images)


class VisualQuestionModel(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.visual_path = VisualInputPath()
        self.requires_grad_(False)
        self.eval()

    def forward(self, images, *, question=QUESTION, normal=False):
        if isinstance(images, dict):
            if set(images) != {"image", "question"}:
                raise ValueError("visual-question input requires image and question fields")
            question, images = images["question"], images["image"]
        if isinstance(question, str):
            valid = question == QUESTION
        elif isinstance(question, (tuple, list)):
            valid = len(question) == len(images) and all(q == QUESTION for q in question)
        else:
            valid = False
        if not valid:
            raise ValueError("this lightweight task accepts its documented digit question only")
        visual = images if normal else self.visual_path(images)
        return self.backbone(normalize(visual))


@torch.no_grad()
def predict(model, data, *, normal=False, batch_size=250):
    images, questions = data["images"], data["questions"]
    if len(images) != len(questions):
        raise ValueError("image and question counts differ")
    return torch.cat([
        model({"image": images[i:i + batch_size], "question": questions[i:i + batch_size]}, normal=normal)
        for i in range(0, len(images), batch_size)
    ])


def digit_answers(logits):
    return [str(digit) for digit in logits.argmax(-1).tolist()]

