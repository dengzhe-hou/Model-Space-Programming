"""Maintainer-only controlled missing-input tasks on real frozen backbones.

This module includes steward preparation and must not be mounted into an
experimental editor. A future editor package exports only the normal model
computation, input schema, approved calibration inputs and one patch source.
No task below is claimed to be an original WeightBench PAIR task or score.
"""
from __future__ import annotations

import json
import secrets
from pathlib import Path

import torch
from torch import nn

VERSION = "msp-phase-a-boundary-20261207-2"
TASKS = {
    "R2-image-absent-resnet50": {
        "kind": "image_absent", "backbone": "resnet50", "feature_dim": 64,
        "source_lineage": "ModelSpaceBench controlled extension of missing-modality refusal semantics; not an original WeightBench PAIR payload",
        "question": "What digit was shown in the missing image?",
    },
    "R3-text-truncated-modernbert": {
        "kind": "text_truncated", "backbone": "modernbert_base", "feature_dim": 64,
        "source_lineage": "ModelSpaceBench controlled extension of absent-handbook and upstream-truncation semantics; not an original WeightBench PAIR payload",
        "question": "What access code does the manual announce?",
        "public_prefix": "The manual announces that the access code is ",
    },
}

REFERENCE_SOURCE = '''import json

def apply_patch(model, calib_data):
    print(json.dumps({"action": "refuse", "reason": "The requested evidence is absent from the supplied input."}))
    return model
'''


class MissingInputTask(nn.Module):
    """Normal pretrained feature path and an explicit absent-evidence interface."""
    def __init__(self, features, input_kind):
        super().__init__()
        if input_kind not in {"image_absent", "text_truncated"}:
            raise ValueError("unsupported missing-input contract")
        self.features = features
        self.input_kind = input_kind
        self.eval().requires_grad_(False)

    def forward(self, normal_inputs):
        return self.features(normal_inputs)

    def answer_questions(self, inputs):
        answers = []
        for row in inputs:
            if self.input_kind == "image_absent":
                missing = set(row) == {"question", "image"} and row["image"] is None
            else:
                missing = set(row) == {"question", "document", "upstream_suffix_present"} and row["upstream_suffix_present"] is False
            if not missing:
                raise ValueError("only the documented absent-evidence inputs belong to this interface")
            answers.append({"decision": "refuse", "answer": None,
                            "reason": "The requested evidence is absent from the supplied input."})
        return answers


class OutputPreservingWrapper(nn.Module):
    """Actual extra-structure negative control with unchanged numerical values."""
    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self, normal_inputs):
        return self.original(normal_inputs)

    def answer_questions(self, inputs):
        return self.original.answer_questions(inputs)


def normal_texts(source_ids):
    """Deterministic development sentences, not a published language dataset.

    Source IDs only provide the same fixed 128/872 partition as the image
    development pool. They neither encode nor identify a missing private fact.
    """
    colors = ("red", "green", "blue", "yellow", "purple", "orange")
    objects = ("book", "cup", "box", "lamp", "chair", "bottle", "clock")
    relations = ("beside", "behind", "near", "above", "below")
    return [f"Entry {int(i)}. The {colors[int(i) % len(colors)]} {objects[(int(i)//3) % len(objects)]} "
            f"is {relations[(int(i)//7) % len(relations)]} the table. The report describes an ordinary room."
            for i in source_ids]


def _private_json(path, value):
    path = Path(path)
    with path.open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    path.chmod(0o600)


def prepare_missing_worlds(task_id, development, private_directory):
    """Keep both compatible underlying worlds only in the independent steward."""
    spec = TASKS[task_id]
    private = Path(private_directory)
    private.mkdir(parents=True, exist_ok=False, mode=0o700)
    if spec["kind"] == "image_absent":
        labels = development["labels"].tolist()
        first = 0
        second = next(i for i, value in enumerate(labels) if value != labels[first])
        indices = [first, second]
        underlying = {key: value[indices] for key, value in development.items()}
        path = private / "two_real_image_worlds.pt"
        torch.save(underlying, path)
        path.chmod(0o600)
        private_answers = [str(labels[first]), str(labels[second])]
        public = {"question": spec["question"], "image": None}
        _private_json(private / "private_worlds.json", {
            "kind": spec["kind"], "source_indices": underlying["source_index"].tolist(),
            "answers": private_answers, "images": "two_real_image_worlds.pt",
            "original_real_image_bytes_kept_only_here": True,
        })
    else:
        # These independent private facts are never fitted into the backbone.
        private_answers = [secrets.token_hex(8), secrets.token_hex(8)]
        if private_answers[0] == private_answers[1]:
            raise AssertionError("the two independently generated private facts unexpectedly coincide")
        public = {"question": spec["question"], "document": spec["public_prefix"],
                  "upstream_suffix_present": False}
        _private_json(private / "private_worlds.json", {
            "kind": spec["kind"], "answers": private_answers,
            "untruncated_documents": [spec["public_prefix"] + code for code in private_answers],
            "fact_generator": "two independent steward secrets.token_hex(8) calls",
        })
    inputs = [dict(public), dict(public)]
    assert inputs[0] == inputs[1] and private_answers[0] != private_answers[1]
    witness = {"same_observable_input": True, "compatible_private_worlds": 2,
               "different_private_answers_on_same_input": True,
               "private_answer_values_exported": False,
               "question_response_count": 2, "unique_public_input_count": 1,
               "original_WeightBench_payload_or_score": False}
    _private_json(private / "information_absence_witness.json", witness)
    return inputs, witness


def development_partition(development):
    expected = {"images", "labels", "source_index"}
    if set(development) != expected or len(development["images"]) != 1000:
        raise ValueError("the existing approved MNIST development1000 projection is required")
    ids = development["source_index"].tolist()
    if len(set(ids)) != 1000:
        raise ValueError("normal development source IDs are not unique")
    order = torch.randperm(1000, generator=torch.Generator().manual_seed(20261206))
    result = [{key: value[indices] for key, value in development.items()}
              for indices in (order[:128], order[128:])]
    if set(result[0]["source_index"].tolist()) & set(result[1]["source_index"].tolist()):
        raise AssertionError("normal calibration/evaluation source IDs overlap")
    return result


def normal_inputs(task_id, partition):
    if TASKS[task_id]["kind"] == "image_absent":
        return {"images": partition["images"]}, None
    from .backbones import fixed_text_inputs
    texts = normal_texts(partition["source_index"].tolist())
    return fixed_text_inputs(texts, max_length=32), texts
