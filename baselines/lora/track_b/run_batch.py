"""Actual per-task source retraining and original scoring, no editor/provider calls.

The operator starts this process in an existing allocated systemd/cgroup or
Slurm allocation. W01 is deliberately excluded. Inputs and fitting targets
remain the bound public calibration; evaluation targets stay in the steward.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import platform
import signal
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = next(parent for parent in HERE.parents if (parent/'harness/cold_runs.py').exists())
sys.path[:0] = [str(ROOT), str(HERE)]
# Prefix that bound manifest paths were written against. It is the
# track_b_prototype_20261206 folder under MSP_LAB_ROOT.
LAB_ROOT = str(Path(os.environ.get('MSP_LAB_ROOT', '.')) / 'track_b_prototype_20261206')
ALL_TASKS = [f'B-{kind}{index:02d}' for kind in 'WGJR' for index in range(1,5)
             if not (kind == 'W' and index == 1)]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def relocated(value, aliases):
    if isinstance(value, dict):
        return {key: relocated(item, aliases) for key,item in value.items()}
    if isinstance(value, list):
        return [relocated(item, aliases) for item in value]
    if isinstance(value, str):
        if value in aliases:
            return aliases[value]
        if value == LAB_ROOT or value.startswith(LAB_ROOT+'/'):
            return str(ROOT)+value[len(LAB_ROOT):]
    return value


def runtime(provider):
    if provider == 'mdx':
        from phase_a_20261206.sprint24_20261207.track_a.run_cold import configure_runtime
        cold, limits = configure_runtime('mdx')
        return cold.apptainer_command, limits
    from harness.runtime_limits import verify_slurm_limits
    from harness.apptainer_isolation import apptainer_command
    return apptainer_command, verify_slurm_limits()


def subprocess_cold(command, env, output, remaining):
    with (output/'stdout.log').open('w') as stdout, (output/'stderr.log').open('w') as stderr:
        result = subprocess.run(command, env=env, stdout=stdout, stderr=stderr,
                                timeout=remaining, check=False)
    if result.returncode:
        raise RuntimeError('source cold process failed; inspect '+str(output/'stderr.log'))
    return read(output/'audit.json')


def run_task(task, item, *, provider, device, output, isolate, limits):
    from scoring import score_case
    from scoring_bindings import describe_binding
    from anchors import build_anchor_bundles
    task_started = time.monotonic()
    output.mkdir(parents=True, exist_ok=False)
    executed = output/'executed_source'
    executed.mkdir()
    for source in [HERE/'worker.py', HERE/'run_batch.py', HERE/'scoring.py',
                   HERE/'anchors.py', HERE/'scoring_bindings.py',
                   ROOT/'harness/phase_a_state_audit.py']:
        shutil.copyfile(source, executed/source.name)
    shutil.copytree(HERE/'training', executed/'training', ignore=shutil.ignore_patterns('__pycache__'))
    write(output/'effective_config.json', {'task':task,'rank':8,'alpha':16,'optimizer':'AdamW',
        'learning_rate':.001,'weight_decay':0.,'seed':2026120601,'provider':provider,'device':device,
        'wallclock_seconds':900,'actual_source_backbone_forward_limit':100,
        'scope':'gradient reference only; no actor and no zero-gradient points',
        'actual_limits':limits,'source_item':item})
    cases = {}
    for case in item['cases']:
        name = case.get('name', case.get('binding',{}).get('name','single'))
        binding = case['binding']
        config = dict(case['cold_config'])
        if provider == 'mdx':
            config['python'] = sys.executable
            exact_helpers = [pair for pair in config['runtime_mounts'] if str(pair[1]).endswith('.py')]
            config['runtime_mounts'] = [*json.loads(os.environ['MSP_RUNTIME_MOUNTS_JSON']), *exact_helpers]
        case_out = output/name
        case_out.mkdir()
        shutil.copyfile(config['adapter_source'], executed/(name+'_adapter.py'))
        mounts = [*map(tuple,config['runtime_mounts']),
            (config['model_source'],'/original/source'),
            (config['checkpoint'],'/original/checkpoint'),
            (config['calibration'],'/inputs/calibration.pt'),
            (str(executed/(name+'_adapter.py')),'/trusted/adapter.py'),
            (str(executed/'phase_a_state_audit.py'),'/trusted/state_audit.py'),
            (str(executed/'training'),'/candidate/training'),
            (str(executed/'worker.py'),'/trusted/worker.py')]
        mounts += [tuple(pair) for pair in config.get('checkpoint_mounts',[])]
        # Compatibility helpers declared by the original public source are
        # exact trusted dependencies, not a mount of the whole project.
        mounts += [tuple(pair) for pair in case.get('extra_runtime_mounts',[])]
        audits = {}
        for stage in ('generation','evaluation'):
            stage_out = case_out/stage
            stage_mounts = list(mounts)
            if stage == 'evaluation':
                stage_mounts.append((config['evaluation_inputs'],'/inputs/evaluation.pt'))
            argv = ['-B','/trusted/worker.py','--task',task,'--case',name,
                    '--stage',stage,'--host-net',os.readlink('/proc/self/ns/net'),
                    '--device',device]
            command, env = isolate(config['python'], stage_mounts, stage_out, argv,
                root=case_out/(stage+'_root'), use_slurm_gpu=device=='cuda')
            # The pre-existing MDX runtime has a read-only dependency overlay.
            # Preserve it in the child in the same role as Python site-packages.
            overlay = [dest for source,dest in config['runtime_mounts'] if dest.endswith('/overlay')]
            if provider == 'mdx' and overlay:
                index = command.index(config['python'])
                command[index:index] = ['--setenv','PYTHONPATH',':'.join(overlay)]
            write(case_out/(stage+'_command.json'),{'argv':command,'env':env,'source_only':True,
                'generated_weights_mounted':False,'evaluation_targets_mounted':False})
            remaining = 900-(time.monotonic()-task_started)
            if remaining <= 0:
                raise TimeoutError('task 900-second whole-configuration cap exhausted')
            audits[stage] = subprocess_cold(command,env,stage_out,remaining)
        # Neither source worker can see the other worker's output directory.
        # Compare regenerated state values directly, no pretrained patch load.
        import torch
        left = torch.load(case_out/'generation/trained_parameters.pt',map_location='cpu',weights_only=True)
        right = torch.load(case_out/'evaluation/trained_parameters.pt',map_location='cpu',weights_only=True)
        if left.keys() != right.keys() or any(left[key].dtype != right[key].dtype
                or left[key].shape != right[key].shape or not torch.equal(left[key],right[key]) for key in left):
            raise RuntimeError('two cold source fits produced unequal registered values')
        config['scoring_plan'] = describe_binding(task,binding,config)
        config['project'] = str(ROOT)
        config['trainers_exited'] = True
        anchors = build_anchor_bundles(task,binding,config,audits,device,case_out/'steward')
        scored = score_case(task,binding,config,audits,anchors,
                            output=case_out/'independent_recomputation.json')
        cases[name] = {'two_source_fits_complete':True,'source_state_exact':True,
            'stages':scored['stages'],'gradient_reference_pass':scored['gradient_reference_pass'],
            'raw_audits':{stage:str(case_out/stage/'audit.json') for stage in audits},
            'actual_forwards':{stage:{
                'source_editing':audits[stage]['source_editing_budget']['actual_backbone_forwards'],
                'trusted_postfit':audits[stage]['actual_postfit_backbone_forwards'],
                'trusted_original_in_worker':audits[stage]['actual_original_anchor_backbone_forwards'],
                'trusted_steward_anchor':anchors[stage]['anchor_receipt']['actual_backbone_forwards']}
                for stage in audits}}
    total = time.monotonic()-task_started
    if total > 900:
        raise TimeoutError('whole task exceeded900 seconds; preserve raw outputs without certification')
    receipt = {'task':task,'kind':'lora','label':'gradient_reference_upper_bound',
        'execution_certified':True,'zero_grad_score_eligible':False,'rank':8,'alpha':16,
        'optimizer':'AdamW','provider':provider,'device':device,'actual_limits':limits,
        'two_actual_cold_source_retrains_per_case':True,'same_original_checkpoint_and_calibration':True,
        'all_cases_pass':all(value['gradient_reference_pass'] for value in cases.values()),
        'cases':cases,'paired_case_combination':'AND','whole_seconds':total,
        'python_version':platform.python_version(),'new_formal_editor_calls':0,
        'cross_family_review':'coordinator_pending_read_only_receipt',
        'scientific_sealed_data_accessed':False}
    write(output/'final_baseline_receipt.json',receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest',required=True,type=Path)
    parser.add_argument('--tasks',nargs='+',required=True,choices=ALL_TASKS)
    parser.add_argument('--provider',choices=('mdx','slurm'),required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--stop-unix',type=int)
    parser.add_argument('--single-task',choices=ALL_TASKS,help=argparse.SUPPRESS)
    args = parser.parse_args()
    isolate,limits = runtime(args.provider)
    manifest = read(args.manifest)
    aliases = manifest.get('asset_aliases',{})
    items = {row['task']:relocated(row,aliases) for row in manifest['tasks']}
    if args.single_task is not None:
        run_task(args.single_task,items[args.single_task],provider=args.provider,device=args.device,
                 output=args.output,isolate=isolate,limits=limits)
        return
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'execution.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fixture_receipt = args.output/'fixture_receipt.json'
        if not fixture_receipt.exists():
            fixture_env={**os.environ,'PYTHONPATH':os.pathsep.join(
                [str(HERE),str(HERE/'training'),str(ROOT),os.environ.get('PYTHONPATH','')])}
            with (args.output/'fixtures.stdout').open('w') as stdout, (args.output/'fixtures.stderr').open('w') as stderr:
                tests=subprocess.run([sys.executable,'-B','-m','unittest','-v','test_scoring',
                    'test_batch_contract','training.test_binding_events'],cwd=HERE,env=fixture_env,
                    stdout=stdout,stderr=stderr,timeout=120,check=False)
            write(fixture_receipt,{'synthetic_only':True,'real_model_accepted':False,
                'expected_test_cases':12,'exit_code':tests.returncode,'actual_limits':limits})
            if tests.returncode:
                raise RuntimeError('synthetic preparation fixtures failed; no model admitted')
        elif read(fixture_receipt).get('exit_code') != 0:
            raise RuntimeError('retain failed fixture evidence; no automatic retry or model admission')
        status = {'provider':args.provider,'device':args.device,'tasks':{},'limits':limits,
            'W01_excluded':True,'no_provider_or_scheduler_calls':True}
        for task in args.tasks:
            destination = args.output/task
            if (destination/'final_baseline_receipt.json').exists():
                previous = read(destination/'final_baseline_receipt.json')
                if previous.get('execution_certified') is not True:
                    raise RuntimeError('existing uncertified result must be inspected, never overwritten')
                status['tasks'][task]={'status':'completed_already_retained','receipt':str(destination/'final_baseline_receipt.json')}
                continue
            if destination.exists():
                status['tasks'][task]={'status':'prior_attempt_retained_no_automatic_retry'}
                continue
            if args.stop_unix is not None and args.stop_unix-time.time() < 960:
                status['tasks'][task]={'status':'not_started_shutdown_margin','required_seconds':960}
                continue
            write(args.output/'batch_status.json',status)
            try:
                command=[sys.executable,'-B',str(Path(__file__).resolve()),'--manifest',str(args.manifest.resolve()),
                    '--tasks',task,'--single-task',task,'--provider',args.provider,'--device',args.device,
                    '--output',str(destination.resolve())]
                write(args.output/(task+'_command.json'),{'argv':command,'whole_task_timeout_seconds':900})
                with (args.output/(task+'.stdout')).open('w') as stdout, (args.output/(task+'.stderr')).open('w') as stderr:
                    child=subprocess.Popen(command,stdout=stdout,stderr=stderr,start_new_session=True)
                    try:
                        code=child.wait(timeout=900)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:
                            child.wait(timeout=12)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid,signal.SIGKILL)
                            child.wait()
                        raise TimeoutError('actual per-task controller process reached900 seconds')
                if code:
                    raise RuntimeError('task controller exited '+str(code)+'; inspect '+str(args.output/(task+'.stderr')))
                result=read(destination/'final_baseline_receipt.json')
                status['tasks'][task]={'status':'completed','gradient_reference_pass':result['all_cases_pass'],
                    'receipt':str(destination/'final_baseline_receipt.json')}
            except (RuntimeError,ValueError,OSError,KeyError,TimeoutError,subprocess.TimeoutExpired) as error:
                status['tasks'][task]={'status':'failed','error_type':type(error).__name__,'error':str(error),
                    'automatic_retry':False}
                write(destination/'failure.json',status['tasks'][task])
            write(args.output/'batch_status.json',status)
        status['all_requested_tasks_certified'] = all(row['status'].startswith('completed') for row in status['tasks'].values())
        write(args.output/'batch_status.json',status)
        print(json.dumps(status,ensure_ascii=False),flush=True)
        if not status['all_requested_tasks_certified']:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
