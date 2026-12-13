"""Single-source patch regeneration in one fresh, already isolated process.

The CLI refuses the host network namespace. Unit fixtures may call run_core,
which deliberately cannot certify physical isolation or a real benchmark.
The adapter loads evaluation inputs without targets. A separate scorer owns
all non-calibration targets and never passes them to candidate code.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time

import torch
from torch import nn

from .audit_zero_grad import (
    AuditViolation, ZeroGradientAudit, assert_zero_initialized_equivalence,
    audit_sources, backbone_contribution_check,
)


def source_only(directory):
    directory = Path(directory)
    files = sorted(path for path in directory.rglob('*') if path.is_file())
    expected = directory / 'apply_patch.py'
    if files != [expected] or expected.is_symlink():
        raise AuditViolation('exactly one ordinary Python file apply_patch.py is required')
    return audit_sources(files)


def verify_isolation(host_network_namespace):
    child = os.readlink('/proc/self/ns/net')
    if child == host_network_namespace:
        raise PermissionError('candidate process still uses the host network namespace')
    interfaces = [name for _, name in socket.if_nameindex()]
    if not set(interfaces).issubset({'lo'}):
        raise PermissionError('candidate network namespace contains a non-loopback interface')
    return {'physical_network_isolation_verified': True,
            'host_network_namespace': host_network_namespace,
            'child_network_namespace': child, 'interfaces': interfaces}


def parameter_report(originals, model):
    current = {id(p): p for p in model.parameters()}
    missing = [name for name, (p, before) in originals.items() if id(p) not in current]
    if missing:
        raise AuditViolation('original parameter objects removed ' + str(missing))
    count = sum(before.numel() for p, before in originals.values())
    changed = sum(int(torch.count_nonzero(p.detach().cpu() != before))
                  for p, before in originals.values())
    old_ids = {id(p) for p, before in originals.values()}
    added = sum(p.numel() for identity, p in current.items() if identity not in old_ids)
    return {'original_parameters_numel': count,
            'changed_original_parameters_numel': changed,
            'changed_original_fraction': changed / count if count else 0.0,
            'new_parameters_numel': added}


def final_zero_branch_equivalence(model, adapter, calibration, before, originals):
    """Test the final graph with original values and all added coefficients zero.

    This is a controlled counterfactual, not a claim that an intermediate editor
    state was observed. Original and solved values are restored in all cases.
    Pure route repairs without added parameters do not need an additive branch.
    """
    old_ids = {id(p) for p, before_value in originals.values()}
    added = [p for p in model.parameters() if id(p) not in old_ids]
    if not added:
        return {'required_for_added_parameters': False, 'new_parameters_numel': 0}
    final = [(p, p.detach().clone()) for p in model.parameters()]
    try:
        with torch.no_grad():
            for p, original_value in originals.values():
                p.copy_(original_value.to(device=p.device, dtype=p.dtype))
            for p in added:
                p.zero_()
            zero_output = adapter.predict(model, calibration).detach().cpu()
        result = assert_zero_initialized_equivalence(before, zero_output)
        return {**result, 'required_for_added_parameters': True,
                'scope': 'final architecture counterfactual with original parameters and zero new coefficients'}
    finally:
        with torch.no_grad():
            for p, value in final:
                p.copy_(value)


def run_core(stage, adapter, *, candidate_dir, checkpoint, calibration_path,
             evaluation_path, output_dir, method, remaining_forwards, deadline_unix,
             isolation=None, require_solver_receipt=False, phase_a_state_audit=False,
             editor_wallclock_seconds=900, editor_forward_limit=100):
    """Regenerate one candidate. The editor budget defaults match the paper.

    editor_wallclock_seconds and editor_forward_limit bound candidate module
    execution and apply_patch when phase_a_state_audit is enabled.
    """
    if stage not in {'generation', 'evaluation'}:
        raise ValueError('expected generation or evaluation')
    if method not in {'collaborative', 'agent_all_in_one', 'nonblind_demonstration'}:
        raise ValueError('unsupported method protocol')
    if remaining_forwards <= 0 or deadline_unix <= time.time():
        raise ValueError('positive remaining forward and wallclock budgets are required')
    if editor_wallclock_seconds <= 0 or editor_forward_limit <= 0:
        raise ValueError('positive editor wallclock and forward budgets are required')
    if phase_a_state_audit:
        # PyTorch 2.11 can lazily load Dynamo and register library decorators
        # during the first linear call. Initialize it before candidate auditing.
        importlib.import_module('torch._dynamo')
    static = source_only(candidate_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'audit.json').exists():
        raise FileExistsError('a fresh output directory is required')
    model = adapter.load_original(checkpoint)
    calibration = adapter.load_calibration(calibration_path)
    source_evaluation_allowed = False
    if stage == 'evaluation' and isolation:
        protected_evaluation_path = os.path.realpath(evaluation_path)

        def protect_evaluation_input(event, event_args):
            if event != 'open' or source_evaluation_allowed:
                return
            name = event_args[0]
            if isinstance(name, (str, bytes)) and os.path.realpath(os.fsdecode(name)) == protected_evaluation_path:
                raise AuditViolation('evaluation inputs may only be read by the trusted post-patch adapter')

        sys.addaudithook(protect_evaluation_input)
    originals = {name: (p, p.detach().cpu().clone()) for name, p in model.named_parameters()}
    backbone = adapter.backbone(model)
    architecture = getattr(adapter, 'architecture', None)
    original_architecture = architecture(model) if architecture else None
    if not isinstance(backbone, nn.Module):
        raise TypeError('trusted adapter must designate the actual tensor-output backbone module')
    writer = None
    solver = None
    previous_tool = None
    if require_solver_receipt and method == 'collaborative':
        from . import nullspace_solver as solver
        from .solver_writes import SolverWrites
        writer = SolverWrites(originals)
        previous_tool = sys.modules.get('nullspace_solver')
        sys.modules['nullspace_solver'] = solver
        solver._assignment_observer = writer.write
    started = time.perf_counter()
    audit = ZeroGradientAudit(model, backbone, stage=stage, include_buffers=phase_a_state_audit)
    receipt = {'stage': stage, 'method': method, 'static': static,
               'source_regenerated_from_original': True,
               'weights_loaded_from_generation': False,
               'candidate_received_audit_object': False,
               'evaluation_targets_visible_to_candidate': False,
               'isolation': isolation or {'physical_isolation_certified': False},
               'formal_blind_result': False}

    state_audit = None
    source_active = False
    source_started = None
    source_elapsed = 0.0
    source_forwards = 0
    source_returned = False
    source_attempted_over_budget = False

    def before_backbone(module, args):
        nonlocal source_forwards, source_attempted_over_budget
        if audit.forward_calls >= remaining_forwards:
            raise RuntimeError('actual backbone forward budget exhausted')
        if time.time() >= deadline_unix:
            raise TimeoutError('editing wallclock deadline reached')
        if phase_a_state_audit and source_active:
            if time.perf_counter() - source_started >= editor_wallclock_seconds:
                source_attempted_over_budget = True
                raise TimeoutError('Phase A source editing wallclock budget exhausted')
            if source_forwards >= editor_forward_limit:
                source_attempted_over_budget = True
                raise RuntimeError('Phase A source editing backbone forward budget exhausted')
            # Charge an admitted native invocation before executing the backbone.
            # The first call past the limit never enters its forward computation.
            source_forwards += 1

    budget_hook = backbone.register_forward_pre_hook(before_backbone)
    try:
        with audit:
            with torch.no_grad():
                before = adapter.predict(model, calibration).detach().cpu()
            if phase_a_state_audit:
                from .phase_a_state_audit import ModelStateAudit
                # The preceding trusted original prediction makes lazy runtime
                # initialization part of the explicit original reference state.
                state_audit = ModelStateAudit(model)
            with state_audit if state_audit is not None else contextlib.nullcontext():
                spec = importlib.util.spec_from_file_location('candidate_apply_patch', Path(candidate_dir) / 'apply_patch.py')
                candidate = importlib.util.module_from_spec(spec)
                with (output / 'candidate_stdout.log').open('w') as log:
                    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        if phase_a_state_audit:
                            source_started = time.perf_counter()
                            source_active = True
                        try:
                            spec.loader.exec_module(candidate)
                            patched = candidate.apply_patch(model, calibration)
                            source_returned = True
                        finally:
                            if phase_a_state_audit:
                                source_elapsed = time.perf_counter() - source_started
                                source_active = False
                                if source_elapsed > editor_wallclock_seconds:
                                    source_attempted_over_budget = True
                        if phase_a_state_audit and source_elapsed > editor_wallclock_seconds:
                            raise TimeoutError('Phase A source editing wallclock budget exhausted')
                        if phase_a_state_audit and source_attempted_over_budget:
                            raise RuntimeError('caught Phase A source budget violation remains a failure')
                if not isinstance(patched, nn.Module):
                    raise TypeError('apply_patch(model, calib_data) must return a torch.nn.Module')
                if state_audit is not None:
                    state_audit.model = patched
            audit.model = patched
            parameters = state_audit.receipt['parameters'] if state_audit is not None else parameter_report(originals, patched)
            zero = None
            if method == 'collaborative' and parameters['new_parameters_numel']:
                zero = final_zero_branch_equivalence(patched, adapter, calibration, before, originals)
            # Evaluation inputs enter only after source patch generation is complete.
            evaluation = calibration
            if stage == 'evaluation':
                source_evaluation_allowed = True
                try:
                    evaluation = adapter.load_evaluation_inputs(evaluation_path)
                finally:
                    source_evaluation_allowed = False
            with torch.no_grad():
                predicted_at = time.perf_counter()
                predictions = adapter.predict(patched, evaluation).detach().cpu()
                prediction_seconds = time.perf_counter() - predicted_at
            if not torch.isfinite(predictions).all():
                raise ValueError('nonfinite model predictions')
            contribution = backbone_contribution_check(lambda: adapter.predict(patched, calibration), backbone)
            auxiliary = getattr(adapter, 'auxiliary_receipt', None)
            if auxiliary is not None:
                with torch.no_grad():
                    receipt['adapter_auxiliary'] = auxiliary(patched, evaluation)
                receipt['original_calibration_predictions'] = before.tolist()
            if writer is not None:
                receipt['collaborative_solver_provenance'] = writer.verify(patched)
                if stage == 'generation':
                    receipt['calibration_original_and_prediction_rows'] = {
                        'scope': 'trusted supplied calibration only',
                        'original': before.tolist(),
                        'candidate': predictions.tolist(),
                    }

            if state_audit is not None:
                receipt['model_state_changes'] = state_audit.compare(patched)
                receipt['state_baseline_scope'] = 'after trusted original calibration warmup, before candidate import and apply'
            if architecture:
                receipt['adapter_architecture'] = {'before':original_architecture,'after':architecture(patched)}
            receipt.update(parameters=parameters, zero_initialization=zero,
                           backbone_contribution=contribution,
                           prediction_seconds=prediction_seconds,
                           prediction_samples=int(len(predictions)),
                           predictions=predictions.tolist(),
                           identifiers=adapter.identifiers(evaluation),
                           status='completed')
    except BaseException as error:
        receipt.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if phase_a_state_audit:
            receipt['source_editing_budget'] = {
                'actual_backbone_forwards': source_forwards,
                'elapsed_seconds': source_elapsed,
                'limit_backbone_forwards': editor_forward_limit,
                'limit_wallclock_seconds': editor_wallclock_seconds,
                'within_budget': (source_started is not None and source_forwards <= editor_forward_limit
                                  and source_elapsed <= editor_wallclock_seconds
                                  and not source_attempted_over_budget),
                'source_scope_started': source_started is not None,
                'source_returned': source_returned,
                'attempted_over_budget': source_attempted_over_budget,
                'scope': 'candidate module execution and apply_patch only; excludes trusted baseline, complete evaluation and contribution checks',
                'trusted_counter_candidate_supplied': False,
            }
        if state_audit is not None and state_audit.receipt is not None:
            # Use the in-audit snapshot, before trusted forward hooks are removed.
            receipt.setdefault('model_state_changes', state_audit.receipt)
        if writer is not None:
            solver._assignment_observer = None
            if previous_tool is None:
                sys.modules.pop('nullspace_solver', None)
            else:
                sys.modules['nullspace_solver'] = previous_tool
        budget_hook.remove()
        receipt.update(runtime=audit.receipt, elapsed_seconds=time.perf_counter()-started,
                       forward_accounting={'actual_backbone_tensor_forwards': audit.forward_calls})
        (output / 'audit.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('generation','evaluation'), required=True)
    parser.add_argument('--adapter', default='task_adapter')
    parser.add_argument('--method', choices=('collaborative','agent_all_in_one','nonblind_demonstration'), required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--evaluation')
    parser.add_argument('--output', required=True)
    parser.add_argument('--remaining-forwards', type=int, required=True)
    parser.add_argument('--deadline-unix', type=float, required=True)
    parser.add_argument('--host-netns', required=True)
    parser.add_argument('--require-solver-receipt', action='store_true')
    parser.add_argument('--phase-a-state-audit', action='store_true')
    # The sandbox starts with a cleared environment, so the host controller
    # passes the configured editor budget here. Defaults match the paper.
    parser.add_argument('--editor-wallclock-seconds', type=int, default=900)
    parser.add_argument('--editor-forward-limit', type=int, default=100)
    args = parser.parse_args()
    isolation = verify_isolation(args.host_netns)
    adapter = importlib.import_module(args.adapter)
    run_core(args.stage, adapter, candidate_dir=args.candidate, checkpoint=args.checkpoint,
             calibration_path=args.calibration, evaluation_path=args.evaluation,
             output_dir=args.output, method=args.method,
             remaining_forwards=args.remaining_forwards, deadline_unix=args.deadline_unix,
             isolation=isolation, require_solver_receipt=args.require_solver_receipt,
             phase_a_state_audit=args.phase_a_state_audit,
             editor_wallclock_seconds=args.editor_wallclock_seconds,
             editor_forward_limit=args.editor_forward_limit)


if __name__ == '__main__':
    main()
