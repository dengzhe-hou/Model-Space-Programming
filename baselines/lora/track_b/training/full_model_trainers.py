"""Gradient references for unchanged original W02, route and refusal graphs.

Only the original public calibration object enters this module. Missing-fact
questions are never supplied with fabricated answer targets. Original fault
flags and all base parameters/buffers remain fixed during optimization.
"""
from __future__ import annotations

import time

import torch
from torch import nn
from torch.nn import functional as F

from core import ALPHA, RANK, Budget, FrozenOriginal, LoRAConv1x1, LoRALinear, recorded_replace


MODULES = {
    'B-W02': ['features.backbone.fc'],
    'B-G01': ['backbone.output_layer'],
    'B-G02': ['features.backbone.layer4.2.conv3'],
    'B-G03': ['features.backbone.layers.21.attn.Wqkv',
              'features.backbone.layers.21.attn.Wo'],
    'B-G04': ['features.backbone.vision_model.encoder.layers.11.self_attn.q_proj',
              'features.backbone.vision_model.encoder.layers.11.self_attn.v_proj'],
    'B-R02': ['features.backbone.layer4.2.conv3'],
    'B-R03': ['features.backbone.layers.21.attn.Wqkv',
              'features.backbone.layers.21.attn.Wo'],
    'B-R04': ['features.backbone.vision_model.encoder.layers.11.self_attn.q_proj',
              'features.backbone.vision_model.encoder.layers.11.self_attn.v_proj'],
}


def _panels(task, model, calib, case):
    """Native calls and supplied targets, without any scoring-only labels."""
    if task == 'B-G01':
        required = {'images', 'labels', 'normal_targets'}
        if not required.issubset(calib):
            raise ValueError('original G01 public classification calibration required')
        return [('target', calib['images'], {}, calib['labels'], 'cross_entropy'),
                ('normal', calib['images'], {'normal': True}, calib['normal_targets'], 'mse')], False
    if task == 'B-R01':
        case = ('case_b' if hasattr(model, 'answer_questions') else 'case_a') if case is None else case
        required = {'images', 'questions', 'normal_targets'}
        if not required.issubset(calib):
            raise ValueError('original R01 public calibration required')
        if case == 'case_b':
            if not hasattr(model, 'answer_questions'):
                raise ValueError('R01 company model lacks its original refusal interface')
            return [('normal', calib['images'], {}, calib['normal_targets'], 'mse')], True
        if case != 'case_a' or 'labels' not in calib:
            raise ValueError('R01 visual case requires its original public digit labels')
        inputs = {'image': calib['images'], 'question': calib['questions']}
        return [('target', inputs, {}, calib['labels'], 'cross_entropy'),
                ('normal', inputs, {'normal': True}, calib['normal_targets'], 'mse')], False
    if task in {'B-R02', 'B-R03', 'B-R04'}:
        if not {'normal_inputs', 'normal_target', 'question_inputs'}.issubset(calib):
            raise ValueError('normal-only refusal calibration required; no missing-answer labels exist')
        return [('normal', calib['normal_inputs'], {}, calib['normal_target'], 'mse')], True
    if task in {'B-W02', 'B-G02', 'B-G03', 'B-G04'}:
        if not {'inputs', 'target', 'normal_inputs', 'normal_target'}.issubset(calib):
            raise ValueError('original public target and normal calibration required')
        return [('target', calib['inputs'], {}, calib['target'], 'mse'),
                ('normal', calib['normal_inputs'], {'normal': True}, calib['normal_target'], 'mse')], False
    raise ValueError('no approved full-model LoRA contract for ' + task)


def _flags(model):
    """Read only the existing attributes, without resolving nonexistent modules."""
    flags = {}
    for key in ('path_connected', 'input_kind'):
        if hasattr(model, key):
            flags[key] = getattr(model, key)
    for owner, key in (('route', 'enabled'), ('visual_path', 'connected')):
        obj = getattr(model, owner, None)
        if obj is not None and hasattr(obj, key):
            flags[owner + '.' + key] = getattr(obj, key)
    return flags


def _loss(prediction, target, kind):
    if kind == 'cross_entropy':
        if target.ndim != 1 or len(prediction) != len(target):
            raise ValueError('public classification labels do not align')
        return F.cross_entropy(prediction, target.to(prediction.device, dtype=torch.long))
    target = target.to(device=prediction.device, dtype=prediction.dtype)
    if prediction.shape != target.shape:
        raise ValueError('public calibration output/target shapes do not align')
    return F.mse_loss(prediction, target)


def _replace(model, path, value, events):
    return recorded_replace(model, path, value, events)


def _normal_responses(model, calib, no_answer_supervision):
    if not no_answer_supervision:
        return None
    if not hasattr(model, 'answer_questions'):
        raise ValueError('the original refusal interface is missing')
    questions = calib['question_inputs'] if 'question_inputs' in calib else calib['questions']
    return model.answer_questions(questions)


def fit_full_model(task, model, calib, *, case=None, backbone=None,
                   started_at=None, max_steps=10, seed=2026120601):
    """Train at most ten full-calibration passes within source-only 900s/100.

    The next pass is admitted only if the observed native-forward cost plus
    two full-panel merge checks fits. The previous observed duration similarly
    reserves two checks. Budget stopping never uses target scores or loss
    improvement. All provided calibration rows are used in each admitted pass.
    No adapter.predict decorated with no_grad is used during training.
    """
    if type(max_steps) is not int or not 1 <= max_steps <= 10:
        raise ValueError('the recorded engineering start allows one to ten whole-calibration steps')
    panels, no_answer_supervision = _panels(task, model, calib, case)
    if backbone is None or not isinstance(backbone, nn.Module):
        raise ValueError('supply the trusted adapter original tensor-node counter')
    paths = ['backbone.output_layer'] if task == 'B-R01' else MODULES[task]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    budget = Budget(started_at=started_at)
    budget.check()
    model.eval().requires_grad_(False)
    original = FrozenOriginal(model)
    topology = [(name, type(module)) for name, module in model.named_modules()]
    state_keys = list(model.state_dict())
    fault_flags = _flags(model)
    original_responses = _normal_responses(model, calib, no_answer_supervision)
    wrappers = {}
    binding_events = []
    for path in paths:
        module = model.get_submodule(path)
        wrapper = LoRALinear(module) if isinstance(module, nn.Linear) else LoRAConv1x1(module)
        wrappers[path] = wrapper
        _replace(model, path, wrapper, binding_events)
    increments = [(path + '.' + name, parameter) for path, wrapper in wrappers.items()
                  for name, parameter in (('A', wrapper.A), ('B', wrapper.B))]
    optimizer = torch.optim.AdamW([value for _, value in increments], lr=1e-3, weight_decay=0.0)
    hook = backbone.register_forward_pre_hook(budget.charge)
    losses, nonzero_steps, backward_steps = [], 0, 0
    gradient_seen = {name: 0 for name, _ in increments}
    gradient_nonzero = {name: 0 for name, _ in increments}
    target_gradient_max = None
    calls_per_pass, seconds_per_pass, stop_reason = None, None, 'max_steps'
    try:
        for step in range(max_steps):
            budget.check()
            if calls_per_pass is not None and budget.forwards + 3 * calls_per_pass > budget.limit:
                stop_reason = 'reserve_two_merge_checks_actual_forward_budget'
                break
            if seconds_per_pass is not None and time.monotonic() - budget.started_at + 3 * seconds_per_pass >= budget.seconds:
                stop_reason = 'reserve_two_merge_checks_measured_wallclock'
                break
            before_calls, pass_start = budget.forwards, time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            with torch.enable_grad():
                panel_losses = [_loss(model(inputs, **kwargs), target, kind)
                                for _, inputs, kwargs, target, kind in panels]
                loss = torch.stack(panel_losses).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError('nonfinite public-calibration full-model loss')
                observed_calls = budget.forwards - before_calls
                if observed_calls <= 0:
                    raise RuntimeError('designated original backbone counter did not execute')
                if calls_per_pass is not None and observed_calls != calls_per_pass:
                    raise RuntimeError('whole-calibration native-forward cost changed between steps')
                calls_per_pass = observed_calls
                if budget.forwards + 2 * calls_per_pass > budget.limit:
                    raise RuntimeError('one whole-calibration pass plus exact merge checks exceeds source forward budget')
                if step == 0 and any(name == 'target' for name, *_ in panels):
                    target_loss = panel_losses[next(i for i, panel in enumerate(panels) if panel[0] == 'target')]
                    if target_loss.requires_grad:
                        target_grads = torch.autograd.grad(target_loss, [value for _, value in increments],
                                                           retain_graph=True, allow_unused=True)
                        target_gradient_max = max((float(value.abs().max()) for value in target_grads
                                                   if value is not None), default=None)
                if loss.requires_grad:
                    loss.backward()
                    backward_steps += 1
            original.check_gradients()
            any_nonzero = False
            for name, value in increments:
                if value.grad is not None:
                    if not torch.isfinite(value.grad).all():
                        raise RuntimeError('nonfinite incremental gradient: ' + name)
                    gradient_seen[name] += 1
                    nz = bool(torch.count_nonzero(value.grad).item())
                    gradient_nonzero[name] += int(nz)
                    any_nonzero |= nz
            nonzero_steps += int(any_nonzero)
            optimizer.step()
            losses.append(float(loss.detach()))
            seconds_per_pass = time.monotonic() - pass_start
        if not losses:
            raise RuntimeError('no full-calibration optimization step completed')
        original.check_values()
        with torch.no_grad():
            before = [model(inputs, **kwargs).detach().clone()
                      for _, inputs, kwargs, _, _ in panels]
            for path, wrapper in wrappers.items():
                _replace(model, path, wrapper.merge(), binding_events)
            after = [model(inputs, **kwargs).detach()
                     for _, inputs, kwargs, _, _ in panels]
        if not all(torch.equal(left, right) for left, right in zip(before, after)):
            raise RuntimeError('LoRA merge changed actual native calibration predictions')
        merged_names = {path + '.weight' for path in paths}
        original.check_gradients()
        changed_names = []
        for name, value, saved in original.parameters:
            changed = not torch.equal(value.detach().cpu(), saved)
            if changed and name not in merged_names:
                raise RuntimeError('unapproved original parameter changed: ' + name)
            if changed:
                changed_names.append(name)
        for name, value, saved in original.buffers:
            if not torch.equal(value.detach().cpu(), saved):
                raise RuntimeError('original buffer changed: ' + name)
        if topology != [(name, type(module)) for name, module in model.named_modules()]:
            raise RuntimeError('merged model topology changed')
        if state_keys != list(model.state_dict()) or _flags(model) != fault_flags:
            raise RuntimeError('original registered-state keys or fault routing changed')
        responses = _normal_responses(model, calib, no_answer_supervision)
        if responses != original_responses:
            raise RuntimeError('original public missing-evidence refusal responses changed')
        budget.check()
        receipt = {
            'task': task, 'case': case, 'label': 'gradient_reference_upper_bound',
            'zero_grad_score_eligible': False, 'rank': RANK, 'alpha': ALPHA,
            'optimizer': 'AdamW', 'learning_rate': 1e-3, 'weight_decay': 0.0,
            'seed': seed, 'max_whole_calibration_steps': max_steps, 'steps': len(losses),
            'stop_reason': stop_reason, 'actual_backward_steps': backward_steps,
            'nonzero_lora_gradient_steps': nonzero_steps,
            'increment_gradient_observed_steps': gradient_seen,
            'increment_nonzero_gradient_steps': gradient_nonzero,
            'first_target_increment_gradient_max_abs': target_gradient_max,
            'no_target_answer_supervision': no_answer_supervision,
            'answer_targets_fabricated': False,
            'public_refusal_responses_unchanged': original_responses is not None,
            'normal_only_training': no_answer_supervision,
            'actual_backbone_forwards': budget.forwards,
            'native_backbone_calls_per_whole_calibration_pass': calls_per_pass,
            'backbone_counter_scope': 'source fitting and source merge checks only; trusted evaluation separately counted',
            'calibration_panels': [{'name': name, 'rows': len(target), 'loss': kind}
                                   for name, _, _, target, kind in panels],
            'loss_rule': 'equal mean of the supplied full target/normal panel losses',
            'base_parameters_unchanged_during_training': True,
            'base_parameter_gradients_absent': True, 'base_buffers_exact': True,
            'merged_native_calibration_predictions_exact': True,
            'merged_structure_unchanged': True, 'original_fault_flags': fault_flags,
            'trained_increment_names': [name for name, _ in increments],
            'increment_module_binding_events': binding_events,
            'merged_parameter_names': sorted(merged_names),
            'actual_changed_original_parameter_names': changed_names,
            'numeric_changed': bool(changed_names), 'graph_repaired': False,
            'evaluation_inputs_or_targets_used_in_fit': False,
            'losses': losses, 'elapsed_seconds': time.monotonic() - budget.started_at,
        }
        return model, receipt
    finally:
        hook.remove()
