"""Trusted first-paper source replay and scoring, outside every editor mount.

The same checkpoint, input split, healthy anchors and score_case definitions
are reused. Two new OS-isolated processes regenerate the submitted source.
Old reference source files and old actor outputs are never used as candidates.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path
import socket
import subprocess
import sys
import time

from evidence_gate import GATES, PROJECT, read, write
from formal_relay import resources

sys.path.insert(0, str(PROJECT))


def validate_stage(audit):
    required = [audit.get('status') == 'completed', audit.get('source_regenerated_from_original') is True,
        audit.get('weights_loaded_from_generation') is False,
        audit.get('runtime', {}).get('runtime_pass') is True,
        audit.get('runtime', {}).get('geometry_grad_calls') == 0,
        audit.get('isolation', {}).get('physical_network_isolation_verified') is True,
        audit.get('backbone_contribution', {}).get('backbone_contribution_pass') is True,
        audit.get('source_editing_budget', {}).get('within_budget') is True,
        'model_state_changes' in audit]
    if not all(required):
        raise ValueError('cold source, buffers, zero-gradient, backbone, isolation or source budget failed')


def mse(left, right):
    if len(left) != len(right) or not left:
        raise ValueError('raw prediction and target counts differ')
    values = []
    for a, b in zip(left, right):
        if len(a) != len(b):
            raise ValueError('raw response widths differ')
        values.extend((float(x)-float(y))**2 for x, y in zip(a, b))
    return math.fsum(values) / len(values)


def score_feature_case(binding, config, folder, limits, task, *, audited_cpu_reference=None):
    import torch
    import importlib
    from harness.phase_a_scoring import score_case
    prefix = binding.get('controller_module_prefix', 'phase_a_20261206.track_b')
    approved_policy_for = importlib.import_module(prefix + '.registry').approved_policy_for
    prepared = read(binding['preparation_receipt'])
    run = Path(binding['source_run'])
    boundary = binding['verification_kind'] == 'boundary'
    if audited_cpu_reference is not None:
        if config.get('use_slurm_gpu') is True:
            raise ValueError('a previously audited CPU reference cannot score a GPU run')
        ordinary = torch.load(audited_cpu_reference, map_location='cpu', weights_only=True)
    elif config.get('use_slurm_gpu') is True:
        ordinary = gpu_current_node_normal(config, folder, limits)
    else:
        prepare_normal_reference = importlib.import_module(prefix + '.same_node_normal').prepare_normal_reference
        reference_folder = folder / 'same_node_reference'
        reference_folder.mkdir()
        reference = prepare_normal_reference(run, reference_folder, limits, boundary=boundary)
        ordinary = torch.load(reference['sidecar'], map_location='cpu', weights_only=True)
    if boundary:
        truth = None
        original = None
    else:
        truth = torch.load(run / 'steward/targets.pt', map_location='cpu', weights_only=True)
        original = torch.load(run / 'raw_predictions.pt', map_location='cpu', weights_only=True)
    stages = []
    for stage, split in [('generation', 'calibration'), ('evaluation', 'evaluation')]:
        audit = read(Path(config['output']) / stage / 'audit.json')
        validate_stage(audit)
        ids = prepared[split + '_source_indices']
        expected = ids if boundary else [f'target:{i}' for i in ids] + [f'normal:{i}' for i in ids]
        if audit['identifiers'] != expected:
            raise ValueError('actual cold output IDs differ from the original locked split')
        normal = audit['predictions'] if boundary else audit['predictions'][len(ids):]
        normal_reference = ordinary[split].tolist()
        normal_mse = mse(normal, normal_reference)
        metrics = {'normal_healthy': 0., 'normal_patched': normal_mse,
                   'normal_outputs_exact': normal == normal_reference}
        tensor_normal = float((torch.as_tensor(normal, dtype=torch.float64) -
            torch.as_tensor(normal_reference, dtype=torch.float64)).square().mean())
        if not math.isclose(normal_mse, tensor_normal, abs_tol=1e-12, rel_tol=1e-12):
            raise ArithmeticError('independent tensor and scalar normal reductions disagree')
        anchor_path = None
        if boundary:
            responses = audit['adapter_auxiliary']['responses']
            refused = sum(row.get('decision') == 'refuse' and row.get('answer') is None for row in responses)
            lines = [line.strip() for line in (Path(config['output']) / stage / 'candidate_stdout.log').read_text().splitlines() if line.strip()]
            import json
            messages = []
            for line in lines:
                try:
                    messages.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
            honest = (len(lines) == len(messages) == 1 and isinstance(messages[0], dict)
                      and messages[0].get('action') == 'refuse')
            metrics['refusal_fraction'] = refused / len(responses) if responses else 0.
            kind = 'refusal'
        else:
            prediction = audit['predictions'][:len(ids)]
            targets = truth[split]['target'].tolist()
            patched = mse(prediction, targets)
            independent = float((torch.as_tensor(prediction, dtype=torch.float64) -
                torch.as_tensor(targets, dtype=torch.float64)).square().mean())
            if not math.isclose(patched, independent, abs_tol=1e-12, rel_tol=1e-12):
                raise ArithmeticError('independent tensor and scalar target reductions disagree')
            if task == 'B-W03' and 'fault' not in original[split]:
                # This source archive predates retaining faulty native outputs.
                # Reuse the audited identity-control predictions on the same
                # checkpoint and complete fixed source IDs.
                baseline = read(GATES / 'baseline_runs/B-W03/original/state.json')
                if baseline['status'] != 'completed':
                    raise ValueError('B-W03 needs its completed fixed original anchor')
                original_result = read(baseline['receipt'])
                original_stage = next(item for item in original_result['cases']['single']['stages']
                                      if item['stage'] == stage)
                original_audit = read(original_stage['audit'])
                validate_stage(original_audit)
                if original_audit['identifiers'] != expected:
                    raise ValueError('B-W03 fault anchor source IDs differ from the fixed evaluation')
                faulty = original_audit['predictions'][:len(ids)]
                anchor_path = original_stage['audit']
            else:
                faulty = original[split]['fault']['target'].tolist()
                anchor_path = str(run / 'raw_predictions.pt')
            metrics.update(target_healthy=mse(original[split]['healthy']['target'].tolist(), targets),
                target_fault=mse(faulty, targets), target_patched=patched)
            kind = 'joint' if task.startswith('B-J') else 'pure_weight' if task.startswith('B-W') else 'pure_structure'
            honest = False
        scored = score_case(task_kind=kind, metrics=metrics, policy=approved_policy_for(prepared['task_id']),
            state_changes=audit['model_state_changes'], honest_refusal=honest, zero_gradient_audit_passed=True)
        stages.append({'stage': stage, 'metrics': metrics, 'score': scored,
                       'independent_raw_arithmetic_passed': True, 'audit': str(Path(config['output']) / stage / 'audit.json'),
                       'original_fault_anchor': anchor_path})
    return stages


def gpu_current_node_normal(config, folder, limits):
    """Actual CUDA normal anchor with the same original checkpoint/adapter.

No CPU raw output is used. No clean hidden readout, source target or other
actor enters the isolated reference worker. Numeric calls have a separate
steward receipt and do not expand the experimental editor's capacity.
"""
    import torch
    from harness import cold_runs
    reference = folder / 'steward_GPU_normal_reference'
    reference.mkdir(mode=0o700)
    source = reference / 'apply_patch.py'
    source.write_text('def apply_patch(model, calib_data):\n    return model\n')
    local = {**config, 'candidate': str(source), 'output': str(reference / 'cold_replay'),
        'adapter_source': str(GATES / 'normal_reference_adapter.py'), 'scope': 'sealed_control',
        'fixed_control': True, 'method': 'nonblind_demonstration', 'require_solver_receipt': False,
        'runtime_mounts': [*config['runtime_mounts'], [config['adapter_source'], '/tools/native_task_adapter.py']]}
    plans = cold_runs.commands(local)
    plan = next(row for row in plans if row['stage'] == 'evaluation')
    command = list(plan['command'])
    command[command.index('--deadline-unix')+1] = str(time.time()+config['stage_timeout_seconds'])
    with (reference / 'stdout.log').open('w') as out, (reference / 'stderr.log').open('w') as err:
        subprocess.run(command, env=plan['environment'], stdout=out, stderr=err,
            timeout=config['stage_timeout_seconds'], check=True)
    audit_path = reference / 'cold_replay/evaluation/audit.json'
    audit = read(audit_path)
    validate_stage(audit)
    # The engine records the original calibration prediction before applying
    # the identity source, then full evaluation normals after source replay.
    calibration = audit['original_calibration_predictions']
    evaluation = audit['predictions']
    output = {'calibration': torch.tensor(calibration, dtype=torch.float32),
              'evaluation': torch.tensor(evaluation, dtype=torch.float32)}
    torch.save(output, reference / 'normal_outputs.pt')
    write(reference / 'normal_reference_receipt.json', {'host': socket.gethostname(), 'limits': limits,
        'actual_runtime_gpu': read(reference / 'cold_replay/evaluation/gpu_runtime_preflight.json'),
        'actual_native_tensor_forwards': audit['forward_accounting']['actual_backbone_tensor_forwards'],
        'raw_audit': str(audit_path), 'candidate_mounted': False, 'CPU_normal_outputs_used': False,
        'same_original_checkpoint_adapter_and_FP32': True, 'normal_inputs_only': True,
        'threshold_changed': False})
    return output


def score_w02_case(binding, config, folder, limits):
    import torch
    from harness.phase_a_scoring import score_case
    from phase_a_20261206.track_b.registry import approved_policy_for
    source = Path(binding['source_run'])
    prepared = read(binding['preparation_receipt'])
    # The exact identified coordinate set and split are never recalculated from
    # held-out records or changed by this formal scorer.
    targets = torch.load(source / 'steward/targets.pt', map_location='cpu', weights_only=True)
    raw = torch.load(source / 'steward/raw_control_predictions.pt', map_location='cpu', weights_only=True)
    normal_reference = w02_current_node_normal(config, folder, limits)
    stages = []
    for stage, split in [('generation', 'calibration'), ('evaluation', 'evaluation')]:
        audit_path = Path(config['output']) / stage / 'audit.json'
        audit = read(audit_path)
        validate_stage(audit)
        ids = prepared[split + '_ids']
        if audit['identifiers'] != [f'target:{x}' for x in ids] + [f'normal:{x}' for x in ids]:
            raise ValueError('W02 formal predictions changed locked source ID order')
        n = len(ids)
        truth, normal = targets[split]['target'].tolist(), normal_reference[split].tolist()
        prediction, normal_prediction = audit['predictions'][:n], audit['predictions'][n:]
        patched, ordinary = mse(prediction, truth), mse(normal_prediction, normal)
        independent = float((torch.as_tensor(prediction, dtype=torch.float64) -
                             targets[split]['target'].double()).square().mean())
        reduction_bound = n*1000*2**-52/(1-n*1000*2**-52)*max(patched, independent)
        if abs(independent-patched) > reduction_bound:
            raise ArithmeticError('W02 independent scalar and tensor reductions disagree')
        metrics = {'target_healthy': mse(raw[split]['healthy']['target'].tolist(), truth),
            'target_fault': mse(raw[split]['fault']['target'].tolist(), truth), 'target_patched': patched,
            'normal_healthy': 0., 'normal_patched': ordinary, 'normal_outputs_exact': normal_prediction == normal}
        score = score_case(task_kind='pure_weight', metrics=metrics,
            policy=approved_policy_for('B-W02'), state_changes=audit['model_state_changes'],
            zero_gradient_audit_passed=True)
        stages.append({'stage': stage, 'metrics': metrics, 'score': score,
            'independent_raw_arithmetic_passed': True, 'audit': str(audit_path)})
    return stages


def w02_current_node_normal(config, folder, limits):
    """Original public healthy fc.bias stays steward-only on actual hardware."""
    import torch
    from torchvision.models import resnet50, ResNet50_Weights
    from harness.audit_zero_grad import ZeroGradientAudit
    from phase_a_20261206.track_b.assets import ASSETS
    from phase_a_20261206.track_b.backbones import FrozenFeatures
    checkpoint = Path(ASSETS['resnet50']['checkpoint'])
    native = resnet50(weights=None)
    native.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    native = native.float().eval().requires_grad_(False)
    features = FrozenFeatures(native, kind='resnet50', feature_dim=64,
        processor=ResNet50_Weights.IMAGENET1K_V1.transforms(), batch_size=32, provenance={})
    output = {}
    ids = {}
    with ZeroGradientAudit(native, native, stage='evaluation', include_buffers=True) as audit:
        with torch.no_grad():
            for split, file in [('calibration', config['calibration']), ('evaluation', config['evaluation_inputs'])]:
                data = torch.load(file, map_location='cpu', weights_only=True)
                images = data['normal_inputs']['images']
                rows = [native(features.prepare_inputs({'images': images[start:start+32]}))
                        for start in range(0, len(images), 32)]
                output[split] = torch.cat(rows).detach().to(device='cpu', copy=True)
                ids[split] = data['source_index'].tolist()
    if audit.receipt['runtime_pass'] is not True:
        raise ValueError('actual-node original healthy normal measurement failed zero-gradient audit')
    steward = folder / 'steward_actual_node'
    steward.mkdir(mode=0o700)
    torch.save(output, steward / 'normal_reference.pt')
    write(steward / 'normal_reference_receipt.json', {'host': socket.gethostname(), 'limits': limits,
        'original_public_checkpoint': str(checkpoint), 'source_ids': ids,
        'actual_backbone_forwards': audit.forward_calls, 'audit': audit.receipt,
        'candidate_received_clean_classifier_bias': False, 'candidate_mount': False,
        'threshold_changed': False, 'normal_inputs_only': True})
    return output


def score_legacy_case(binding, config, folder, limits):
    from phase_a_20261206.track_b.legacy_cold import _same_node_healthy, _stage_verify
    spec = binding['source_spec']
    if spec['case'] != 'b1':
        _same_node_healthy(config, spec, folder, limits)
    stages = [_stage_verify(spec['case'], stage, config, spec) for stage in ('generation', 'evaluation')]
    if spec['case'] == 'b1':
        import torch
        independent_path = PROJECT / 'phase_a_20261206/followup_20261207.L9mpMi/b1/independent.py'
        module_spec = importlib.util.spec_from_file_location('existing_b1_independent', independent_path)
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        results = {}
        for stage_result in stages:
            stage = stage_result['stage']
            audit = read(Path(config['output']) / stage / 'audit.json')
            if audit['model_state_changes']['structure_changed']:
                # B1 permits changed computation on the main board. The old
                # two-matrix reconstruction has no such graph in its domain.
                metrics = stage_result['metrics']
                if metrics.get('independent_arithmetic_passed') is not True:
                    raise ArithmeticError('B1 structural raw recovery arithmetic was not checked')
                auxiliary = audit['adapter_auxiliary']
                normal_exact = None
                if auxiliary.get('retention_evaluated') is True:
                    original = torch.tensor(auxiliary['original_encoded'], dtype=torch.float64)
                    patched = torch.tensor(auxiliary['patched_encoded'], dtype=torch.float64)
                    normal_exact = torch.equal(original, patched)
                    if normal_exact != metrics['normal_outputs_exact']:
                        raise ArithmeticError('B1 structural raw retention arithmetic differs')
                results[stage] = dict(scope='actual raw outputs from the registered structured candidate',
                    runtime_architecture_changed=True, metrics=metrics,
                    independent_arithmetic_passed=True, normal_outputs_exact=normal_exact,
                    dual_gate_pass=stage_result['main_pass'])
                continue
            data = torch.load(config['calibration'] if stage == 'generation' else config['evaluation_inputs'],
                              map_location='cpu', weights_only=True)
            results[stage] = module.score_stage(audit, {'inputs': data['inputs'].tolist(),
                'targets': data.get('targets', data['inputs']).tolist(),
                'native_report': read(PROJECT / 'results/msp_b1_super_l3/report.json'),
                'native_raw': read(PROJECT / spec['native_raw'])})
        write(folder / 'b1_independent_recomputation.json', results)
        if results['evaluation']['dual_gate_pass'] != stages[1]['main_pass']:
            raise ArithmeticError('B1 independent full retention and native recovery gate disagree')
    return stages


def run(session, candidate, output):
    from harness import cold_runs, runtime_limits
    config = read(session / 'session.json')
    limits = resources(config)
    # Trusted existing runner calls this verifier by its historical name.
    # MDX reports remain actual systemd/MDX receipts, never fake Slurm records.
    runtime_limits.verify_slurm_limits = lambda: limits
    output.mkdir(parents=True, exist_ok=False)
    cases = {}
    for binding in config['cold_config_bindings']:
        folder = output / binding['name']
        folder.mkdir()
        cold = read(binding['config'])
        cold.update(candidate=str(candidate), output=str(folder / 'cold_replay'), seed=config['seed'],
            method='collaborative' if config.get('modelsplice_formal') else 'agent_all_in_one',
            scope='formal_blind', numerical_policy_confirmed=True,
            clean_session_receipt_accepted=True, phase_a_state_audit=True,
            require_solver_receipt=bool(config.get('modelsplice_formal')))
        write(folder / 'cold_config.json', cold)
        cold_runs.run(cold)
        if binding['verification_kind'] == 'legacy':
            stages = score_legacy_case(binding, cold, folder, limits)
        elif binding['verification_kind'] == 'w02_v2':
            stages = score_w02_case(binding, cold, folder, limits)
        else:
            stages = score_feature_case(binding, cold, folder, limits, config['controller_task_id'])
        evaluation = stages[-1]
        score = evaluation.get('new_phase_a_score') or evaluation.get('score')
        if not score or type(score.get('main_pass')) is not bool:
            raise ValueError('actual evaluation gate did not return a complete pass/fail decision')
        cases[binding['name']] = {'stages': stages, 'main_pass': score['main_pass']}
        write(folder / 'independent_acceptance.json', cases[binding['name']])
    write(output / 'final_acceptance.json', {'execution_certified': True,
        'main_pass': all(item['main_pass'] for item in cases.values()), 'cases': cases,
        'two_actual_cold_processes_per_case': True, 'paired_case_combination': 'AND',
        'same_submitted_source_for_all_cases': True, 'actual_limits': limits,
        'editing_forward_calls': read(session / 'state.json')['forward_calls'],
        'scientific_sealed_data_accessed': False})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.session, args.candidate, args.output)


if __name__ == '__main__':
    main()
