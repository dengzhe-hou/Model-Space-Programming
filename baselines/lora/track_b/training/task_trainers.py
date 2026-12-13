"""Calibration-only cached-readout LoRA for the existing W/J task graphs.

This is a gradient reference. It never reconnects a path, changes PairMean,
uses discarded pair differences, or trains on evaluation inputs. Native frozen
features are computed once within each cold process and are not persisted.
"""
from __future__ import annotations

import time

import torch
from torch import nn
from torch.nn import functional as F

from core import ALPHA, RANK, Budget, FrozenOriginal, LoRALinear, recorded_replace


SUPPORTED_TASKS = {'B-W03', 'B-W04', 'B-J01', 'B-J02', 'B-J03', 'B-J04'}


def _panels(task, calib):
    if task not in SUPPORTED_TASKS:
        raise ValueError('no calibrated readout training contract for ' + task)
    if task == 'B-J01':
        required = {'pair_images', 'pair_targets', 'pair_source_index', 'normal_images',
                    'normal_targets', 'normal_labels', 'normal_source_index'}
        if set(calib) != required:
            raise ValueError('original J01 calibration fields changed')
        return [('target', calib['pair_images'], calib['pair_targets'], True),
                ('normal', calib['normal_images'], calib['normal_targets'], True)]
    required = {'inputs', 'target', 'normal_inputs', 'normal_target', 'source_index'}
    if not required.issubset(calib) or set(calib) - required - {'pair_source_index'}:
        raise ValueError('original public target/normal calibration fields required')
    return [('target', calib['inputs'], calib['target'], True),
            ('normal', calib['normal_inputs'], calib['normal_target'], task.startswith('B-J'))]


def _head_inputs(task, model, inputs):
    if task in {'B-W03', 'B-W04'}:
        return model.features(inputs)
    if task == 'B-J01':
        return model.features(inputs)[0]
    return model.response_features(inputs)[0]


def _backbone(model):
    if isinstance(getattr(model, 'backbone', None), nn.Module):
        return model.backbone
    features = getattr(model, 'features', None)
    if isinstance(getattr(features, 'backbone', None), nn.Module):
        return features.backbone
    raise ValueError('actual original backbone module must be supplied')


def fit_readout(task, model, calib, *, backbone=None, started_at=None,
                steps=1000, seed=2026120601):
    """Return merged model and actual gradient-reference receipt.

    The supplied backbone node should be the same original tensor-producing
    counter node as the trusted adapter. Only native readout inputs from the
    entire existing calibration set are cached. Merge checks use these frozen
    inputs instead of redundantly rerunning the unchanged backbone. Final
    target and normal scoring must still execute the real model on its actual
    allowed evaluation inputs in the outer trusted worker.
    """
    panels = _panels(task, calib)
    if type(steps) is not int or steps <= 0:
        raise ValueError('positive integer optimizer steps required')
    if not isinstance(model.readout, nn.Linear):
        raise ValueError('original readout must be Linear')
    if task.startswith('B-J') and getattr(model, 'branch', None) is not None:
        raise ValueError('pure-weight reference must start without a difference branch')
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    budget = Budget(started_at=started_at)
    budget.check()
    model.eval().requires_grad_(False)
    original = FrozenOriginal(model)
    topology = [(name, type(module)) for name, module in model.named_modules()]
    state_keys = list(model.state_dict())
    node = _backbone(model) if backbone is None else backbone
    if not isinstance(node, nn.Module):
        raise TypeError('backbone counter must be an original nn.Module')
    hook = node.register_forward_pre_hook(budget.charge)
    cache = []
    binding_events = []
    try:
        with torch.no_grad():
            for name, inputs, target, uses_head in panels:
                budget.check()
                hidden = _head_inputs(task, model, inputs).detach()
                if hidden.ndim != 2 or target.ndim != 2 or len(hidden) != len(target):
                    raise ValueError('native readout inputs and calibration targets do not align')
                if hidden.shape[1] != model.readout.in_features:
                    raise ValueError('native readout feature dimension changed')
                if len(hidden) != 128:
                    raise ValueError('all128 original public calibration rows are required')
                target = target.to(device=hidden.device, dtype=hidden.dtype)
                prediction = model.readout(hidden) if uses_head else hidden
                if prediction.shape != target.shape:
                    raise ValueError('native task output and target dimensions differ')
                cache.append({'name': name, 'hidden': hidden, 'target': target,
                              'uses_head': uses_head})
        original.check_values()
        wrapper = LoRALinear(model.readout)
        recorded_replace(model, 'readout', wrapper, binding_events)
        optimizer = torch.optim.AdamW([wrapper.A, wrapper.B], lr=1e-3, weight_decay=0.0)
        losses = []
        nonzero_gradient_steps = 0
        total_numel = sum(panel['target'].numel() for panel in cache)
        head_panels = sum(panel['uses_head'] for panel in cache)
        for _ in range(steps):
            budget.check()
            optimizer.zero_grad(set_to_none=True)
            loss = sum(F.mse_loss(wrapper(panel['hidden']) if panel['uses_head']
                                 else panel['hidden'], panel['target'], reduction='sum')
                       for panel in cache) / total_numel
            if not torch.isfinite(loss):
                raise RuntimeError('nonfinite public-calibration readout loss')
            loss.backward()
            original.check_gradients()
            gradients = [wrapper.A.grad, wrapper.B.grad]
            if any(value is None or not torch.isfinite(value).all() for value in gradients):
                raise RuntimeError('missing or nonfinite incremental gradient')
            nonzero_gradient_steps += int(any(torch.count_nonzero(value).item() for value in gradients))
            optimizer.step()
            losses.append(float(loss.detach()))
        original.check_values()
        with torch.no_grad():
            before = [wrapper(panel['hidden']).detach().clone() if panel['uses_head']
                      else panel['hidden'].detach().clone() for panel in cache]
            recorded_replace(model, 'readout', wrapper.merge(), binding_events)
            after = [model.readout(panel['hidden']).detach() if panel['uses_head']
                     else panel['hidden'].detach() for panel in cache]
        if not all(torch.equal(left, right) for left, right in zip(before, after)):
            raise RuntimeError('merging LoRA changed cached native readout predictions')
        original.check_values(merged_parameter='readout.weight')
        if list(model.state_dict()) != state_keys:
            raise RuntimeError('merged LoRA left additional registered state')
        if [(name, type(module)) for name, module in model.named_modules()] != topology:
            raise RuntimeError('merged LoRA left a structural change')
        if task.startswith('B-J') and model.branch is not None:
            raise RuntimeError('pure-weight training introduced a difference branch')
        budget.check()
        receipt = {
            'task': task, 'label': 'gradient_reference_upper_bound',
            'zero_grad_score_eligible': False, 'rank': RANK, 'alpha': ALPHA,
            'optimizer': 'AdamW', 'learning_rate': 1e-3, 'weight_decay': 0.0,
            'steps': steps, 'seed': seed, 'actual_backbone_forwards': budget.forwards,
            'readout_training_calls': steps * head_panels,
            'nonzero_lora_gradient_steps': nonzero_gradient_steps,
            'calibration_panels': [{'name': panel['name'], 'rows': len(panel['hidden']),
                                    'readout_in_native_path': panel['uses_head']}
                                   for panel in cache],
            'loss_rule': 'sum squared errors over both supplied panels divided by total target elements',
            'base_parameters_unchanged_during_training': True,
            'base_parameter_gradients_absent': True, 'base_buffers_exact': True,
            'merged_calibration_head_predictions_exact': True,
            'merged_structure_unchanged': True,
            'native_normal_path_preserved': True,
            'original_pair_fold_preserved': task.startswith('B-J'),
            'difference_branch_added': False,
            'merged_parameter_names': ['readout.weight'],
            'trained_increment_names': ['readout.A', 'readout.B'],
            'increment_module_binding_events': binding_events,
            'cached_calibration_features_are_process_local': True,
            'cache_persisted': False, 'evaluation_inputs_or_targets_used_in_fit': False,
            'merge_check_uses_cached_calibration_inputs_not_new_backbone_calls': True,
            'losses': losses, 'elapsed_seconds': time.monotonic() - budget.started_at,
        }
        return model, receipt
    finally:
        cache.clear()
        hook.remove()
