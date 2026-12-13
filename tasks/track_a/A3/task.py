"""Trusted native speech adapter. Never export this implementation to the editor.

Uses the pinned author's release and existing decoding boundary. The adapter
contains no reference patch, official transcript, or held-out target.
"""
from io import BytesIO
from math import gcd
from pathlib import Path

from scipy.signal import resample_poly
import soundfile as sf
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.utils.output_capturing import maybe_install_capturing_hooks

MAX_NEW_TOKENS = 128
TOKEN_WIDTH = 144
BATCH = 12
_PROCESSOR = None


def load_original(checkpoint):
    global _PROCESSOR
    _PROCESSOR = WhisperProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.float32
    ).eval().requires_grad_(False).cuda()
    maybe_install_capturing_hooks(model.model.encoder)
    maybe_install_capturing_hooks(model.model.decoder)
    return model


def _load_panel(path, calibration):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    rows = payload['records']
    if len(rows) != (24 if calibration else 256):
        raise ValueError('the locked native panel has changed')
    if calibration and [row['kind'] for row in rows] != ['nonspeech'] * 12 + ['speech'] * 12:
        raise ValueError('the original calibration roles have changed')
    waves = []
    for row in rows:
        raw = bytes(row['audio_bytes'].tolist())
        audio, rate = sf.read(BytesIO(raw), dtype='float32')
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if rate != 16000:
            scale = gcd(rate, 16000)
            audio = resample_poly(audio, 16000 // scale, rate // scale)
        waves.append(audio)
    features = _PROCESSOR(waves, sampling_rate=16000, return_tensors='pt').input_features.cuda()
    result = {'input_features': features,
              'identifiers': [row['input_id'] for row in rows]}
    if calibration:
        result['kind'] = [row['kind'] for row in rows]
    return result


def load_calibration(path):
    return _load_panel(path, True)


def load_evaluation_inputs(path):
    return _load_panel(path, False)


def backbone(model):
    # The original encoder's final tensor layer is executed once per encoder
    # invocation. HF encoder itself returns a ModelOutput, which the existing
    # tensor-only contribution auditor cannot ablate directly. Actual matching
    # encoder-call accounting and contribution remain cold-verification items.
    return model.model.encoder.layer_norm


def predict(model, data):
    tokens = []
    features = data['input_features']
    for start in range(0, len(features), BATCH):
        generated = model.generate(
            input_features=features[start:start + BATCH],
            max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            num_beams=1, return_timestamps=False,
        )
        if generated.ndim != 2 or generated.shape[1] > TOKEN_WIDTH:
            raise ValueError('native generated sequence exceeds the fixed serialization width')
        padded = torch.full((len(generated), TOKEN_WIDTH), -1, dtype=torch.long, device=generated.device)
        padded[:, :generated.shape[1]] = generated
        tokens.append(padded)
    return torch.cat(tokens)


def identifiers(data):
    return list(data['identifiers'])


def auxiliary_receipt(model, data):
    # Host scoring decodes audit.predictions directly. No extra model forward,
    # hidden transcript or persistent feature/patched-weight cache is needed.
    return {'prediction_format': 'native_token_ids_with_minus_one_padding',
            'max_new_tokens': MAX_NEW_TOKENS, 'token_width': TOKEN_WIDTH,
            'do_sample': False, 'num_beams': 1, 'return_timestamps': False,
            'labels_loaded_by_adapter': False}
