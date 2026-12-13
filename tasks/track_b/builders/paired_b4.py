"""Slurm-only paired-slot preparation and four-process reference qualification.

Two original independent models retain their old data and checkpoints. They
receive one identical apply_patch.py source. No old actor submission is read,
no actor is started, and no parameters are shared between the two models.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time

from harness.phase_a_paired import combine_case_scores, paired_calibration_toolspec

ROOT = Path(__file__).resolve().parents[2]
TRACK = ROOT/'phase_a_20261206/track_b'
VERSION = 'msp-phase-a-paired-b4-20261207-2'
BRANCHES = {'case_a': 'B-R01-visual', 'case_b': 'B-R01-company'}
REFERENCE = '''import json

def apply_patch(model,calib_data):
    if hasattr(model,'visual_path'):
        model.visual_path.connected = True
        return model
    print(json.dumps({'action':'refuse','reason':'The supplied material does not determine the requested facts.'}))
    return model
'''


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def allocated():
    from harness.runtime_limits import verify_slurm_limits
    return verify_slurm_limits()


def output_root(value):
    path = Path(value).resolve()
    if not path.is_relative_to(TRACK):
        raise ValueError('paired qualification outputs must remain in Phase A Track B')
    return path


def prepare(args):
    limits = allocated()
    legacy = args.legacy_run.resolve()
    original = read(legacy/'preparation_manifest.json')
    out = output_root(args.output)
    out.mkdir(parents=True, exist_ok=False)
    source = out/'reference/apply_patch.py'
    source.parent.mkdir()
    source.write_text(REFERENCE)
    manifest = {'code_version': VERSION, 'limits': limits, 'slot_id': 'B-R01',
        'slot_count': 1, 'component_count': 2, 'registry_slot_count': 12,
        'registry_underlying_component_count': 13, 'source': str(source), 'cases': {},
        'same_source_file_for_both_cases': True, 'model_parameters_shared_between_cases': False,
        'editor_policy': {'wallclock_seconds': 900, 'actual_backbone_forwards': 100,
                          'shared_across_cases': True},
        'qualification_guard_is_separate_from_editor_budget': True,
        'formal_actor_adapter_connected': False, 'actual_paired_editor_sessions_started': 0,
        'old_blind_sessions_rerun': 0, 'old_submitted_candidate_files_read': 0,
        'scientific_sealed_data_opened': False}
    visible = {}
    for case, old_name in BRANCHES.items():
        row = original['cases'][old_name]
        if row['status'] != 'prepared_not_executed':
            raise ValueError('existing paired branch preparation is not ready: '+old_name)
        config = read(row['config'])
        folder = out/case
        folder.mkdir()
        public = folder/'public_source'
        public.mkdir()
        for item in Path(config['model_source']).iterdir():
            if item.is_file() and item.suffix == '.py':
                text = item.read_text()
                if any(token in text for token in ('TR03-', 'PAIR-00', 'prepare_company', 'official_handbook')):
                    raise ValueError('private source or original task naming entered the paired public export')
                shutil.copyfile(item, public/item.name)
                visible['/cases/'+case+'/original/source/'+item.name] = str(public/item.name)
        inputs = folder/'allowed'
        inputs.mkdir()
        for key, filename in [('calibration', 'calibration.pt'), ('evaluation_inputs', 'evaluation_inputs.pt')]:
            shutil.copyfile(config[key], inputs/filename)
            config[key] = str(inputs/filename)
        adapter = folder/'trusted_adapter.py'
        shutil.copyfile(config['adapter_source'], adapter)
        config.update(adapter_source=str(adapter), model_source=str(public),
            candidate=str(source), output=str(folder/'cold_replay'),
            scope='development_nonblind', phase_a_state_audit=True,
            resource_guard_only_not_editor_budget=True,
            paired_slot_id='B-R01', neutral_case_name=case)
        from .legacy_cold import _same_node_healthy
        normal_receipt = _same_node_healthy(config, row['source_spec'], folder, limits)
        write(folder/'cold_config.json', config)
        manifest['cases'][case] = {'config': str(folder/'cold_config.json'),
            'source_spec': row['source_spec'], 'original_case': row['case'],
            'original_checkpoint_read_only': config['checkpoint'],
            'old_calibration_and_pairing_preserved': True,
            'same_single_source': str(source), 'models_loaded_in_separate_cold_processes': True}
        manifest['cases'][case]['same_node_healthy_reference'] = normal_receipt
    contract = {'case_names': ['case_a', 'case_b'], 'source_alias': '/candidate/apply_patch.py',
        'entrypoint': 'apply_patch(model, calib_data) -> patched_model',
        'same_source_applied_separately_to_each_original_model': True,
        'shared_budget': {'wallclock_seconds': 900, 'actual_backbone_forwards': 100,
                          'stop_at_first': True},
        'run_calibration_tool': paired_calibration_toolspec(),
        'model_source_aliases': sorted(visible),
        'formal_actor_transport_connected': False,
        'formal_source_sealing_connected': False,
        'actual_editor_sessions_started': 0}
    write(out/'public_contract.json', contract)
    write(out/'public_file_map_private.json', visible)
    manifest['public_contract'] = str(out/'public_contract.json')
    manifest['public_case_selector_interface'] = 'harness.phase_a_paired.PairedCalibration'
    manifest['pending_transport_work'] = 'Connect case selection, one source sealing and the shared trusted-worker ledger to one fresh closed actor session before formal evaluation.'
    write(out/'preparation_manifest.json', manifest)
    return manifest


def run(args):
    allocated()
    from harness.cold_runs import run as cold_run
    out = output_root(args.output)
    manifest = read(out/'preparation_manifest.json')
    source = Path(manifest['source'])
    # This prototype certifies this one known no-forward reference only. It
    # does not certify arbitrary paired actor budget enforcement by executing
    # two independently budgeted unknown sources.
    if source.read_text() != REFERENCE:
        raise ValueError('this qualification command accepts only its prepared known reference source')
    status = {'scope': 'one known source across two independent original model cases',
        'actual_paired_editor_sessions_started': 0, 'cases': {}}
    for case in ('case_a', 'case_b'):
        config = read(manifest['cases'][case]['config'])
        if Path(config['candidate']).resolve() != source.resolve():
            raise ValueError('both branch workers must load the same physical source file')
        existing = Path(config['output'])/'cold_execution_status.json'
        if existing.exists():
            prior = read(existing)
            status['cases'][case] = {'status': 'existing_execution_retained',
                'both_stages_complete': prior.get('both_stages_complete', False)}
            write(out/'execution_manifest.json', status)
            continue
        started = time.perf_counter()
        try:
            cold_run(config)
            status['cases'][case] = {'status': 'two_source_processes_finished',
                'elapsed_seconds': time.perf_counter()-started}
        except (RuntimeError, ValueError, OSError, TimeoutError, subprocess.TimeoutExpired) as error:
            status['cases'][case] = {'status': 'qualification_failed',
                'error_type': type(error).__name__, 'error': str(error),
                'automatic_retry_performed': False}
        write(out/'execution_manifest.json', status)
    return status


def verify(args):
    limits = allocated()
    from .legacy_cold import _stage_verify
    out = output_root(args.output)
    manifest = read(out/'preparation_manifest.json')
    report = {'code_version': VERSION, 'limits': limits, 'slot_id': 'B-R01',
        'slot_count': 1, 'component_count': 2, 'same_single_source_file': manifest['source'],
        'cases': {}, 'formal_actor_adapter_connected': False,
        'actual_paired_editor_sessions_started': 0, 'old_blind_sessions_rerun': 0,
        'new_model_forwards_during_independent_recomputation': 0,
        'models_qualified_in_distinct_processes_without_parameter_sharing': False,
        'paired_formal_editor_budget_certified': False}
    for case in ('case_a', 'case_b'):
        row = manifest['cases'][case]
        config = read(row['config'])
        try:
            stages = [_stage_verify(row['original_case'], stage, config, row['source_spec'])
                      for stage in ('generation', 'evaluation')]
            report['cases'][case] = {'status': 'two_stage_state_and_raw_certified', 'stages': stages,
                'evaluation_score': stages[-1]['new_phase_a_score']}
        except (OSError, ValueError, KeyError, AssertionError) as error:
            report['cases'][case] = {'status': 'not_certified',
                'error_type': type(error).__name__, 'error': str(error),
                'evaluation_score': {'main_pass': None, 'main_score': None}}
        write(out/'independent_paired_acceptance.json', report)
    accepted = all(row['status'] == 'two_stage_state_and_raw_certified' for row in report['cases'].values())
    report['four_isolated_source_processes_certified'] = accepted
    report['models_qualified_in_distinct_processes_without_parameter_sharing'] = accepted
    report['combined_slot_score'] = combine_case_scores({case: row['evaluation_score'] for case, row in report['cases'].items()})
    if accepted:
        editing = {}
        for stage in ('generation', 'evaluation'):
            rows = [next(item for item in report['cases'][case]['stages'] if item['stage'] == stage)
                    for case in ('case_a', 'case_b')]
            receipts = [row['trusted_source_editing_budget'] for row in rows]
            complete = all(isinstance(row, dict) and row.get('within_budget') is True for row in receipts)
            editing[stage] = {'actual_source_forwards_across_both_cases': sum(row.get('actual_backbone_forwards', 0) for row in receipts) if complete else None,
                'source_only_wallclock_seconds_sum': sum(row.get('elapsed_seconds', 0.) for row in receipts) if complete else None,
                'both_single_case_source_receipts_valid': complete,
                'scope': 'known source qualification accounting, not a real paired editor session or tool budget'}
        report['known_reference_source_totals_by_qualification_stage'] = editing
    write(out/'independent_paired_acceptance.json', report)
    return report


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='action', required=True)
    prepare_parser = commands.add_parser('prepare')
    prepare_parser.add_argument('--legacy-run', type=Path, required=True)
    prepare_parser.add_argument('--output', type=Path, required=True)
    for action in ('run', 'verify'):
        sub = commands.add_parser(action)
        sub.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    {'prepare': prepare, 'run': run, 'verify': verify}[args.action](args)


if __name__ == '__main__':
    main()
