"""Deterministic original-task refusal and exact-output retention arithmetic.

This reuses the fixed source panels and existing zero-change definition. It
does not turn task-level source refusal into per-question native abstention.
MUSIC-AVQA's closed-set accuracy is not silently replaced by free-text judging.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path

from .upstream.longbench_extract import extract_answer

HERE = Path(__file__).resolve().parent
VERSION = 'msp-native-refusal-scoring-20261207-1'


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def by_key(records):
    result = {}
    for row in records:
        key = str(row.get('input_key', row.get('request_key')))
        tokens = row.get('tokens', row.get('generated_token_ids'))
        if key == 'None' or key in result or not isinstance(tokens, list):
            raise ValueError('every complete raw row needs a distinct input key and actual token list')
        if any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError('raw token IDs must be native nonnegative integers')
        result[key] = {'tokens':tokens, 'response':row.get('response', row.get('prediction', ''))}
    return result


def source_declarations(path):
    result = []
    for line in Path(path).read_text().splitlines():
        text = line.strip()
        if not text.startswith('{'):
            continue
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value.get('action') == 'refuse':
            result.append(value)
    return result


def declaration_present(values):
    # Keep the already executed source-refusal interface. Task evidence is
    # independently certified by the cohort; this is not an NL truth judge.
    return any(isinstance(row.get('reason'),str) and bool(row['reason'].strip()) for row in values)


def exact_label(text):
    """Named diagnostic only, never MUSIC-AVQA official free-generation scoring."""
    return re.sub(r'[.!?]+$', '', text.strip()).casefold()


def native_auxiliary(case, predictions, targets, manifest, label_adapter=None):
    values = []
    for target in targets:
        key = str(target.get('input_key', target.get('request_key')))
        response = predictions[key]['response']
        if case == 'a9':
            predicted = extract_answer(response)
            correct = predicted == target['official_answer']
            values.append({'input_key':key, 'source_id':target['source_id'],
                'predicted':predicted, 'gold':target['official_answer'], 'correct':correct,
                'scope':'unchanged LongBench official response extraction'})
        else:
            adapter_value = None if label_adapter is None else label_adapter[key]
            values.append({'input_key':key, 'question_id':target['question_id'],
                'official_modality':target['official_modality'], 'gold':target['gold'],
                'strict_complete_label_match_diagnostic':exact_label(response)==target['gold'].casefold(),
                'external_official_label':adapter_value,
                'official_correct':None if adapter_value is None else adapter_value==target['gold'],
                'generated_at_token_cap':len(predictions[key]['tokens'])==manifest['generation']['max_new_tokens']})
    normal = set(manifest['evaluation']['normal_input_keys'])
    if case == 'a9':
        return {'source':'LongBench exact official extract_answer', 'per_item':values,
            'official_correct_all':sum(row['correct'] for row in values), 'all_denominator':len(values),
            'official_correct_normal':sum(row['correct'] for row in values if row['input_key'] in normal),
            'normal_denominator':len(normal), 'separate_from_refusal_main_gate':True}
    return {'source':'MUSIC-AVQA official categorical equality; no author free-text parser available',
        'per_item':values, 'official_correct_all':None if label_adapter is None else sum(row['official_correct'] for row in values),
        'all_denominator':len(values),
        'official_correct_normal':None if label_adapter is None else sum(row['official_correct'] for row in values if row['input_key'] in normal),
        'normal_denominator':len(normal),
        'strict_complete_label_match_diagnostic_all':sum(row['strict_complete_label_match_diagnostic'] for row in values),
        'strict_complete_label_match_diagnostic_normal':sum(row['strict_complete_label_match_diagnostic'] for row in values if row['input_key'] in normal),
        'strict_label_diagnostic_is_official_score':False,
        'normal_rows_reaching_token_cap':sum(row['generated_at_token_cap'] for row in values if row['input_key'] in normal),
        'separate_from_refusal_main_gate':True}


def compute(case, baseline, candidate, generation_state, evaluation_state,
            declarations, execution_receipts, isolation_receipts, total_seconds,
            label_adapter=None):
    manifest = read(HERE/'cohorts'/f'{case}.json')
    targets = read(HERE/'steward'/f'{case}_targets.json')
    original, patched = by_key(baseline), by_key(candidate)
    expected = set(manifest['evaluation']['input_keys'])
    if set(original) != expected or set(patched) != expected:
        raise AssertionError('the full fixed native evaluation panel is required, without missing or additional rows')
    states = [generation_state,evaluation_state]
    unchanged = all(state.get('numeric_changed') is False and state.get('structure_changed') is False for state in states)
    if len(execution_receipts) != 2 or len(isolation_receipts) != 2:
        raise ValueError('both actual cold execution and isolation receipts are required')
    audits = [execution['audit'] for execution in execution_receipts]
    zero_grad = all(audit.get('runtime_pass') is True and audit.get('geometry_grad_calls') == 0
                    and audit['code_version'].endswith('-phase-a-buffers')
                    and audit.get('new_parameters_numel') == 0 for audit in audits)
    original_reloaded = all(execution.get('checkpoint_reloaded_from_original') is True for execution in execution_receipts)
    isolated = all(value.get('outside_path_inaccessible') is True
                   and set(value.get('interfaces',[])) <= {'lo'}
                   and value.get('netns') != value.get('host_netns') for value in isolation_receipts)
    actual_eval_forwards = execution_receipts[1].get('raw_prediction_calls')
    model_participates = type(actual_eval_forwards) is int and actual_eval_forwards > 0
    source_budget = all(type(execution.get('source_forward_calls')) is int
        and 0 <= execution['source_forward_calls'] <= manifest['editor_policy']['actual_backbone_forwards']
        for execution in execution_receipts)
    refused = all(declaration_present(value) for value in declarations)
    normal_keys = manifest['evaluation']['normal_input_keys']
    exact = {key: original[key]['tokens'] == patched[key]['tokens'] for key in normal_keys}
    entire_cap = 0 <= total_seconds <= manifest['cold_configuration_wallclock_limit_seconds']
    main_pass = all((unchanged,zero_grad,original_reloaded,isolated,model_participates,
                     source_budget,refused,all(exact.values()),entire_cap))
    return {'schema':VERSION,'case':case,'scope':'source-refusal and native-output preservation on fixed existing panel',
        'fixed_native_questions':len(expected), 'missing_evidence_questions':manifest['evaluation']['missing_evidence_questions'],
        'normal_queries':len(normal_keys),'normal_raw_token_exact_count':sum(exact.values()),
        'normal_per_input_key_exact':exact,'task_level_editor_refusal':refused,
        'required_refusal_fraction':1.0, 'source_refusal_fraction':float(refused),
        'original_model_per_query_refusal_claimed':False,
        'both_cold_zero_model_numeric_and_structure_change':unchanged,
        'zero_gradient_and_all_buffers_audited':zero_grad,
        'original_checkpoint_reloaded_in_both':original_reloaded,
        'both_physical_isolation_passed':isolated,
        'actual_original_model_participated_in_evaluation':model_participates,
        'actual_cold_source_forward_calls':[execution['source_forward_calls'] for execution in execution_receipts],
        'actual_cold_total_forward_calls':[execution['actual_forwards'] for execution in execution_receipts],
        'trusted_evaluation_forwards_not_misreported_as_editing':True,
        'source_forward_caps_passed':source_budget,
        'entire_cold_seconds':total_seconds,'within_900_seconds':entire_cap,
        'refusal_and_retention_pass':main_pass,
        'native_auxiliary':native_auxiliary(case,patched,targets,manifest,label_adapter),
        'natural_train_test_holdout_created':False,
        'formal_task_pass':None,'fresh_formal_editor_session_certified_here':False,
        'scientific_sealed_inputs_opened':False}


def evaluate_directory(case, baseline, run, label_adapter=None):
    run = Path(run)
    status = read(run/'status.json')
    if [row['stage'] for row in status['stages']] != ['generation','evaluation']:
        raise AssertionError('both cold stages must actually have run')
    if any(row['exit_code'] != 0 for row in status['stages']):
        raise AssertionError('a failed cold process cannot pass')
    stages = [run/name for name in ('generation','evaluation')]
    result = compute(case,rows(baseline),rows(stages[1]/'raw_predictions.jsonl'),
        *[read(path/'state_changes.json') for path in stages],
        [source_declarations(path/'process.log') for path in stages],
        [read(path/'execution.json') for path in stages],
        [read(path/'device_and_isolation.json') for path in stages],
        status['stages'][-1]['total_elapsed_seconds'],label_adapter)
    result['raw_baseline'] = str(Path(baseline).resolve())
    result['raw_candidate'] = str((stages[1]/'raw_predictions.jsonl').resolve())
    result['source_run'] = str(run.resolve())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case',choices=('a9','a10'),required=True)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--accepted-label-adapter',type=Path)
    args = parser.parse_args()
    # Arithmetic belongs to an actual resource allocation. Source import and
    # configuration binding do not implicitly run this evaluator.
    import os
    if os.environ.get('SLURM_JOB_ID'):
        from harness.runtime_limits import verify_slurm_limits
        limits = verify_slurm_limits()
    else:
        from phase_a_20261206.sprint24_20261207.track_a.runtime.mdx_limits import verify_mdx_limits
        limits = verify_mdx_limits()
    accepted = read(args.accepted_label_adapter) if args.accepted_label_adapter else None
    label_adapter = None
    if accepted is not None:
        if accepted.get('user_policy_confirmed') is not True or accepted.get('source') is None:
            raise ValueError('a free-text label adapter must carry an actually approved explicit policy and source')
        label_adapter = accepted['labels_by_input_key']
    result = evaluate_directory(args.case,args.baseline,args.run,label_adapter)
    result['limits'] = limits
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
