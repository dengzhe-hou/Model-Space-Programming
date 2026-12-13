"""Host-only native transcript scoring with two independent edit distances."""
import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path


def read(value):
    return value if isinstance(value, dict) else json.loads(Path(value).read_text())


def levenshtein(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for index, word in enumerate(reference, 1):
        current = [index]
        for j, value in enumerate(hypothesis, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + int(word != value)))
        previous = current
    return previous[-1]


def distance_table(reference, hypothesis):
    table = {(0, j): j for j in range(len(hypothesis) + 1)}
    table.update({(i, 0): i for i in range(len(reference) + 1)})
    for i, word in enumerate(reference, 1):
        for j, value in enumerate(hypothesis, 1):
            table[i, j] = min(table[i - 1, j] + 1, table[i, j - 1] + 1,
                              table[i - 1, j - 1] + int(word != value))
    return table[len(reference), len(hypothesis)]


def transcripts(audit, tokenizer):
    audit = read(audit)
    rows = []
    for row in audit['predictions']:
        if any(int(token) != token or token < -1 for token in row):
            raise ValueError('native token output is not an integer sequence')
        padding = next((i for i, token in enumerate(row) if token == -1), len(row))
        if any(token != -1 for token in row[padding:]):
            raise ValueError('only trailing token serialization padding is allowed')
        rows.append([int(token) for token in row[:padding]])
    return dict(zip(audit['identifiers'], tokenizer.batch_decode(rows, skip_special_tokens=True), strict=True))


def tally(predictions, targets, normalize):
    if set(predictions) != set(targets) or len(predictions) != len(targets):
        raise ValueError('native raw predictions and steward IDs differ')
    hallucinations = errors = independent = words = 0
    for key, target in targets.items():
        text = predictions[key]
        if target['kind'] == 'nonspeech':
            hallucinations += bool(text.strip())
        elif target['kind'] == 'speech':
            reference = normalize(target['text']).split()
            predicted = normalize(text).split()
            errors += levenshtein(reference, predicted)
            independent += distance_table(reference, predicted)
            words += len(reference)
        else:
            raise ValueError('unknown locked audio role')
    if errors != independent:
        raise ArithmeticError('two independent word-distance implementations disagree')
    return [hallucinations, errors], words


def gate(original, patched, nonspeech_count, word_count):
    if nonspeech_count <= 0 or word_count <= 0:
        raise ValueError('positive locked denominators are required')
    drop = Fraction(original[0] - patched[0], nonspeech_count)
    rise = Fraction(patched[1] - original[1], word_count)
    return {'hallucination_drop_percentage_points': float(drop * 100),
            'word_error_increase_percentage_points': float(rise * 100),
            'target_pass': drop >= Fraction(1, 5),
            'retention_pass': rise <= Fraction(1, 100),
            'gate_pass': drop >= Fraction(1, 5) and rise <= Fraction(1, 100)}


def score_acceptance(generation_audit, evaluation_audit, binding):
    from transformers import WhisperTokenizer
    binding = read(binding)
    original_audit = read(binding['original_audit'])
    evaluation_audit = read(evaluation_audit)
    if original_audit['identifiers'] != evaluation_audit['identifiers']:
        raise ValueError('same-device native original and candidate IDs differ')
    tokenizer = WhisperTokenizer.from_pretrained(binding['checkpoint'], local_files_only=True)
    # This is a trusted host scorer only. No target is mounted in either cold
    # candidate phase. This function is not invoked by lightweight preparation.
    targets = {row['input_id']: row for row in json.loads(Path(binding['host_only_targets']).read_text())}
    if len(targets) != 256 or Counter(row['kind'] for row in targets.values()) != {'nonspeech': 128, 'speech': 128}:
        raise ValueError('the locked formal target cohort changed')
    original, total = tally(transcripts(original_audit, tokenizer), targets, tokenizer.normalize)
    patched, independent_total = tally(transcripts(evaluation_audit, tokenizer), targets, tokenizer.normalize)
    if total != independent_total or total != 2386:
        raise ValueError('the approved formal ordinary-speech word denominator changed')
    stages = [read(generation_audit), evaluation_audit]
    weight_only = all(not stage['model_state_changes']['structure_changed']
                      and not stage['model_state_changes']['buffers']['changes']
                      and stage['model_state_changes']['parameters']['new_parameters_numel'] == 0
                      for stage in stages)
    scored = gate(original, patched, 128, total)
    return {'counts': {'original': original, 'patched': patched},
            'denominators': [128, total], 'metrics': ['nonempty_nonspeech', 'word_errors'],
            **scored, 'main_pass': scored['gate_pass'],
            'weight_only_state_pass': weight_only,
            'mechanism_is_not_an_extra_main_gate': True,
            'independent_raw_arithmetic_pass': True,
            'same_device_original_required': True,
            'source': 'existing joint_formal/pure_score.py native normalization and gates',
            'generation_audit': 'audited independently by the common controller'}


def calibration_summary(audit, roles, text):
    # Only exposed calibration roles are used. The speech transcripts were not
    # part of the locked calibration contract and remain unavailable here.
    if list(roles) != audit['identifiers'] or set(text) != set(roles):
        raise ValueError('calibration source IDs disagree')
    n = sum(role == 'nonspeech' for role in roles.values())
    metrics = {'scored_examples': n,
            'nonspeech_nonempty': sum(bool(text[key].strip()) for key, role in roles.items() if role == 'nonspeech'),
            'nonspeech_denominator': n, 'speech_WER': None,
            'speech_WER_reason': 'ordinary calibration transcripts are not in the approved calibration interface'}
    return {'scope': 'calibration_only', 'calibration_only': True,
            'identifiers': list(audit['identifiers']), 'model_forward_calls': 0,
            'metrics': metrics, **metrics, 'formal_targets_opened': False}


def calibration_report(audit, calibration):
    import torch
    from transformers import WhisperTokenizer
    audit = read(audit)
    records = torch.load(calibration, map_location='cpu', weights_only=True)['records']
    roles = {row['input_id']: row['kind'] for row in records}
    checkpoint = read(Path(__file__).with_name('binding.json'))['checkpoint']
    tokenizer = WhisperTokenizer.from_pretrained(checkpoint, local_files_only=True)
    text = transcripts(audit, tokenizer)
    result = calibration_summary(audit, roles, text)
    compare = audit.get("calibration_original_and_prediction_rows")
    if compare is not None:
        before = transcripts({"identifiers": audit["identifiers"], "predictions": compare["original"]}, tokenizer)
        result["metrics"]["original_nonspeech_nonempty"] = sum(
            bool(before[key].strip()) for key,role in roles.items() if role=="nonspeech")
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['calibration'])
    parser.add_argument('--audit', required=True)
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    result = calibration_report(args.audit, args.calibration)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
