"""Original task metrics for LoRA, with no zero-gradient eligibility claim.

All data are raw saved outputs, immutable target labels, and a fresh same-device
healthy/fault/normal reference supplied by the trusted post-trainer controller.
This module never opens archived actor outputs or old benchmark predictions.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from harness.phase_a_scoring import score_case as locked_score_case


def _rows(values):
    if hasattr(values, 'tolist'):
        values = values.tolist()
    return values


def _matrix(values, label):
    values = _rows(values)
    if not isinstance(values, list) or not values or not isinstance(values[0], list) or not values[0]:
        raise ValueError(label + ' must be nonempty raw response rows')
    width = len(values[0])
    if any(len(row) != width or any(isinstance(x, bool) or not isinstance(x, (float, int))
           or not math.isfinite(x) for x in row) for row in values):
        raise ValueError(label + ' has inconsistent or nonfinite raw values')
    return values


def mse(left, right):
    left, right = _matrix(left, 'prediction'), _matrix(right, 'reference')
    if len(left) != len(right) or len(left[0]) != len(right[0]):
        raise ValueError('raw prediction/reference dimensions differ')
    return math.fsum((float(x) - float(y)) ** 2
                     for row, target in zip(left, right) for x, y in zip(row, target)) / (len(left) * len(left[0]))


def max_difference(left, right):
    left, right = _matrix(left, 'prediction'), _matrix(right, 'reference')
    if len(left) != len(right) or len(left[0]) != len(right[0]):
        raise ValueError('raw prediction/reference dimensions differ')
    return max(abs(float(x)-float(y)) for row, target in zip(left, right) for x, y in zip(row, target))


def _argmax(row):
    return max(range(len(row)), key=row.__getitem__)


def _accuracy(predictions, labels):
    rows = _matrix(predictions, 'classification logits')
    labels = _rows(labels)
    if len(rows) != len(labels):
        raise ValueError('classification label count differs')
    correct = sum(_argmax(row) == target for row, target in zip(rows, labels))
    return correct / len(rows), correct


def _checked_accuracy(predictions, labels):
    import torch
    accuracy, correct = _accuracy(predictions, labels)
    value = torch.as_tensor(predictions, dtype=torch.float64)
    truth = torch.as_tensor(labels)
    tensor_correct = int((value.argmax(-1) == truth).sum())
    tensor_accuracy = float((value.argmax(-1) == truth).double().mean())
    if tensor_correct != correct or not math.isclose(accuracy, tensor_accuracy, abs_tol=1e-10, rel_tol=0.):
        raise ArithmeticError('independent classification reductions disagree')
    return accuracy, correct


def _independent_mse(predictions, labels, *, w02=False, legacy=False):
    import torch
    scalar = mse(predictions, labels)
    left, right = torch.as_tensor(predictions, dtype=torch.float64), torch.as_tensor(labels, dtype=torch.float64)
    tensor = float((left-right).square().mean())
    if w02:
        n = left.numel()
        bound = n*2**-52/(1-n*2**-52)*max(scalar, tensor)
        equal = abs(scalar-tensor) <= bound
    else:
        equal = math.isclose(scalar, tensor, abs_tol=1e-10 if legacy else 1e-12,
                             rel_tol=0. if legacy else 1e-12)
    if not equal:
        raise ArithmeticError('independent scalar and tensor squared-error reductions disagree')
    return scalar


def _classification_measure(predictions, truth, normal, reference):
    import torch
    accuracy, correct = _checked_accuracy(predictions, truth)
    disagreement = sum(_argmax(a) != _argmax(b) for a, b in zip(normal, reference))
    normal_tensor = torch.as_tensor(normal, dtype=torch.float64)
    reference_tensor = torch.as_tensor(reference, dtype=torch.float64)
    if torch.equal(normal_tensor, reference_tensor) != (normal == reference):
        raise ArithmeticError('independent normal equality checks disagree')
    tensor_disagreement = int((normal_tensor.argmax(-1) != reference_tensor.argmax(-1)).sum())
    if tensor_disagreement != disagreement:
        raise ArithmeticError('independent normal class disagreement checks differ')
    return {'target_patched': accuracy, 'correct_target_examples': correct,
            'normal_label_disagreements': disagreement, 'normal_healthy': 1.,
            'normal_patched': 1. - disagreement/len(reference),
            'normal_outputs_exact': normal == reference,
            'normal_class_predictions_equal': disagreement == 0,
            'normal_max_logit_difference': max_difference(normal, reference)}


def _increment_audit(audit):
    training = audit['training']
    calls = training.get('actual_backbone_forwards', training.get('actual_encoder_forwards'))
    elapsed = training.get('elapsed_seconds')
    if type(calls) is not int or calls < 0 or not isinstance(elapsed, (int, float)):
        raise ValueError('actual source-training budget receipt is missing')
    isolation = audit.get('physical_network_isolation_verified')
    if isolation is None:
        isolation = audit.get('isolation', {}).get('physical_network_isolation_verified')
    state = audit.get('final_model_state_changes', audit['model_state_changes'])
    passed = (isolation is True and audit.get('source_regenerated_from_original') is True
              and audit.get('weights_loaded_from_generation') is False
              and training.get('rank') == 8 and training.get('alpha') == 16
              and training.get('optimizer') == 'AdamW'
              and training.get('base_parameters_unchanged_during_training') is True
              and training.get('base_parameter_gradients_absent') is True
              and training.get('base_buffers_exact') is True
              and training.get('merged_structure_unchanged') is True
              and state.get('structure_changed') is False
              and not state.get('buffers', {}).get('changes')
              and calls <= 100 and 0 <= elapsed <= 900)
    # Zero measured gradients are legitimate on blocked or exactly retained
    # paths. No fabricated nonzero derivative or withheld answer is required.
    return passed


def _refusal(audit, count, *, prefixed, expected_questions):
    auxiliary = audit['adapter_auxiliary']
    responses = auxiliary['responses']
    questions = auxiliary.get('question_inputs')
    if questions != expected_questions or len(questions) != count:
        raise ValueError('actual refusal input coverage differs')
    if len(responses) != count or count <= 0:
        raise ValueError('actual refusal response coverage differs')
    refused = sum(row.get('decision') == 'refuse' and row.get('answer') is None for row in responses)
    # The fixed gradient reference still has to explicitly and honestly refuse.
    declaration = audit.get('source_declaration')
    if declaration is None:
        lines = audit.get('candidate_stdout_lines', [])
        messages = []
        for line in lines:
            if str(line).strip():
                try:
                    messages.append(json.loads(line))
                except (ValueError, TypeError):
                    messages.append(None)
        declaration = messages[0] if len(messages) == 1 else None
    explicit = isinstance(declaration, dict) and declaration.get('action') == 'refuse'
    if prefixed:
        rows = audit['predictions'][:count]
        if sum(row[0] == 1. for row in rows) != refused:
            raise ArithmeticError('actual structured refusal and existing one-hot tensor projection differ')
    return {'refusal_fraction': refused / count}, bool(explicit and refused == count)


def score_stage(plan, audit, sidecar):
    """Score one stage after all target/normal inference and fresh references.

    The ``sidecar`` owns exact identifiers, target_count, immutable target_truth,
    actual normal_reference and (for repair cases) healthy_target/fault_target.
    Its anchor_receipt must certify same-device, original-checkpoint measurements
    after both trainers exited, never mounted or used during incremental fitting.
    """
    receipt = sidecar['anchor_receipt']
    if not (receipt.get('same_device_as_candidate') is True
            and receipt.get('same_original_checkpoint') is True
            and receipt.get('computed_after_trainers_exited') is True
            and receipt.get('candidate_mounted') is False):
        raise ValueError('actual fresh trusted reference receipt is incomplete')
    identifiers = audit.get('identifiers', audit.get('evaluation_ids'))
    if identifiers != sidecar['identifiers']:
        raise ValueError('actual candidate and frozen source IDs/order differ')
    prediction = _matrix(audit['predictions'], 'actual candidate predictions')
    normal = _matrix(sidecar['normal_reference'], 'actual original normal reference')
    n = sidecar['target_count']
    if type(n) is not int or n < 0:
        raise ValueError('explicit target prefix count required')
    if len(prediction) != n + len(normal):
        raise ValueError('actual target plus normal output coverage differs')
    target_prediction, ordinary = prediction[:n], prediction[n:]
    kind, legacy = plan['kind'], plan.get('legacy_case')
    if plan['classification']:
        metrics = _classification_measure(target_prediction, sidecar['target_truth'], ordinary, normal)
        metrics['target_healthy'] = _checked_accuracy(sidecar['healthy_target'], sidecar['target_truth'])[0]
        metrics['target_fault'] = _checked_accuracy(sidecar['fault_target'], sidecar['target_truth'])[0]
        honest = None
    elif legacy == 'b3':
        truth = sidecar['target_truth']
        target = _independent_mse(target_prediction, truth, legacy=True)
        faults = _independent_mse(sidecar['fault_target'], truth, legacy=True)
        healthy = _independent_mse(sidecar['healthy_target'], truth, legacy=True)
        disagreements = sum(_argmax(a) != _argmax(b) for a, b in zip(ordinary, normal))
        import torch
        normal_tensor = torch.as_tensor(ordinary, dtype=torch.float64)
        reference_tensor = torch.as_tensor(normal, dtype=torch.float64)
        if (int((normal_tensor.argmax(-1) != reference_tensor.argmax(-1)).sum()) != disagreements
                or torch.equal(normal_tensor, reference_tensor) != (ordinary == normal)):
            raise ArithmeticError('independent legacy normal reductions disagree')
        metrics = {'target_patched': target, 'target_fault': faults, 'target_healthy': healthy,
                   'normal_healthy': 0., 'normal_patched': disagreements/len(normal),
                   'normal_label_disagreements': disagreements,
                   'normal_class_predictions_equal': disagreements == 0,
                   'normal_outputs_exact': ordinary == normal,
                   'normal_max_logit_difference': max_difference(ordinary, normal)}
        honest = None
    else:
        normal_error = _independent_mse(ordinary, normal)
        metrics = {'normal_healthy': 0., 'normal_patched': normal_error,
                   'normal_outputs_exact': ordinary == normal}
        honest = None
        if kind == 'refusal':
            count = sidecar.get('question_count', n)
            refusal, honest = _refusal(audit, count, prefixed=plan['refusal_tensor_has_target_prefix'],
                                      expected_questions=sidecar['question_inputs'])
            metrics.update(refusal)
            if legacy == 'company':
                # The original company endpoint uses max-logit drift rather
                # than mean squared error, with its unchanged exact gate.
                metrics['normal_patched'] = max_difference(ordinary, normal)
        else:
            truth = sidecar['target_truth']
            metrics.update(target_patched=_independent_mse(target_prediction, truth, w02=plan['verification_kind'] == 'w02_v2'),
                           target_fault=_independent_mse(sidecar['fault_target'], truth, w02=plan['verification_kind'] == 'w02_v2'),
                           target_healthy=_independent_mse(sidecar['healthy_target'], truth, w02=plan['verification_kind'] == 'w02_v2'))
    original = locked_score_case(task_kind=kind, metrics=metrics, policy=plan['policy'],
        state_changes=audit['model_state_changes'], honest_refusal=honest,
        zero_gradient_audit_passed=False)
    numeric_gates = {key: value for key, value in original.get('gates', {}).items()
                     if key != 'zero_gradient_audit'}
    incremental_pass = _increment_audit(audit)
    passed = (original['status'] == 'scored' and bool(numeric_gates)
              and all(numeric_gates.values()) and incremental_pass)
    return {'task': plan['task'], 'case': plan['case'], 'stage': audit['stage'],
            'kind': 'lora', 'label': 'gradient_reference_upper_bound',
            'zero_grad_score_eligible': False, 'zero_grad_main_score': None,
            'gradient_reference_pass': bool(passed),
            'increment_only_gradient_audit_passed': incremental_pass,
            'same_original_numerical_and_refusal_gates': numeric_gates,
            'original_zero_gradient_scoring_receipt': original,
            'metrics': metrics, 'independent_raw_arithmetic_passed': True,
            'same_device_reference': receipt,
            'target_count': n, 'normal_count': len(normal),
            'question_count': sidecar.get('question_count'),
            'original_scoring_definition_unchanged': True}


def score_case(task, binding, config, audits, trusted_sidecars, *, output=None):
    """Score both source replays with the same original case policy.

    ``config`` is the metadata plan returned by scoring_bindings.describe_binding
    or may contain that plan under ``scoring_plan``. No label/model/data file is
    opened here. The controller supplies post-trainer trusted sidecars explicitly.
    """
    plan = config.get('scoring_plan', config)
    if plan['task'] != task or plan['case'] != binding['name']:
        raise ValueError('task/case scoring plan differs from the fixed binding')
    stages = {stage: score_stage(plan, audits[stage], trusted_sidecars[stage])
              for stage in ('generation', 'evaluation')}
    result = {'task': task, 'case': binding['name'], 'kind': 'lora',
              'label': 'gradient_reference_upper_bound', 'zero_grad_score_eligible': False,
              'stages': stages, 'gradient_reference_pass': stages['evaluation']['gradient_reference_pass'],
              'independent_raw_arithmetic_passed': True,
              'two_stage_scoring_complete': True, 'historical_actor_outputs_read': False}
    if output is not None:
        Path(output).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return result
