"""Prepare and run two separate OS-isolated regenerations, without scoring.

This trusted controller is never exposed through editor file tools. It mounts
only exact files and input subsets. Each stage reloads the same original
checkpoint and executes apply_patch source anew; no model state crosses stages.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from .apptainer_isolation import apptainer_command, slurm_gpu_context
from . import settings

# Sandbox-side modules are mounted from this directory as the package
# /tools/harness inside the sandbox.
CHECK_DIR = Path(__file__).resolve().parent
MODELSPLICE_GATING = settings.REPO_ROOT / 'controls/weight_first/modelsplice_gating.py'
GENERIC_TOOLS = ('__init__.py', 'cold_worker.py', 'audit_zero_grad.py',
                 'probe_tools.py', 'nullspace_solver.py', 'solver_writes.py')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def validate(config):
    if 'use_slurm_gpu' in config and type(config['use_slurm_gpu']) is not bool:
        raise TypeError('use_slurm_gpu must be a trusted boolean setting')
    if config.get('scope') not in {'development_nonblind', 'formal_blind', 'sealed_control'}:
        raise ValueError('explicit development, fixed sealed control, or formal blind scope required')
    if config['scope'] in {'formal_blind', 'sealed_control'}:
        if config.get('numerical_policy_confirmed') is not True:
            raise ValueError('numerical policy still requires user confirmation')
    if config['scope']=='formal_blind' and config.get('clean_session_receipt_accepted') is not True:
        raise ValueError('actual independent clean editor receipt is required')
    if config['scope']=='sealed_control' and config.get('fixed_control') is not True:
        raise ValueError('a sealed reference must be declared as fixed before evaluation')
    output=Path(config['output']).resolve()
    if not output.is_relative_to(settings.work_root()):
        raise ValueError('all outputs must stay in the configured work root')
    if config.get('method') not in {'collaborative','agent_all_in_one','nonblind_demonstration'}:
        raise ValueError('unsupported method')
    if not isinstance(config.get('forward_limit'),int) or config['forward_limit']<=0:
        raise ValueError('explicit positive forward limit required')
    if not isinstance(config.get('stage_timeout_seconds'),int) or config['stage_timeout_seconds']<=0:
        raise ValueError('explicit positive stage timeout required')
    if Path(config['candidate']).is_symlink():
        raise ValueError('candidate source cannot be a symlink')
    if Path(config['candidate']).name!='apply_patch.py':
        raise ValueError('one apply_patch.py source is required')
    return output


def gpu_preflight_bootstrap(host_cgroup):
    """Trusted allocated-process CUDA check, before loading any task model."""
    source = '''import json as _msp_gpu_json, os as _msp_gpu_os
from pathlib import Path as _msp_gpu_Path
import torch as _msp_gpu_torch
_msp_gpu_receipt = {
    'scope': 'allocated-process CUDA visibility and memory reference only, before model loading',
    'cuda_available': _msp_gpu_torch.cuda.is_available(),
    'actual_visible_device_count': _msp_gpu_torch.cuda.device_count(),
    'actual_cuda_visible_devices': _msp_gpu_os.environ.get('CUDA_VISIBLE_DEVICES'),
    'actual_cgroup_membership': _msp_gpu_Path('/proc/self/cgroup').read_text(),
    'host_cgroup_membership': $HOST_CGROUP,
    'device_cgroup_filter_verified_here': False,
    'model_fit_or_peak_verified_here': False,
    'preflight_passed': False,
}
_msp_gpu_path = _msp_gpu_Path('/output/gpu_runtime_preflight.json')
if not _msp_gpu_receipt['cuda_available'] or _msp_gpu_receipt['actual_visible_device_count'] != 1:
    _msp_gpu_path.write_text(_msp_gpu_json.dumps(_msp_gpu_receipt, indent=2)+'\\n')
    raise RuntimeError('allocated cold GPU process must see exactly one working CUDA device')
_msp_gpu_properties = _msp_gpu_torch.cuda.get_device_properties(0)
_msp_gpu_free, _msp_gpu_total = _msp_gpu_torch.cuda.mem_get_info(0)
_msp_gpu_margin = max(4*2**30, int(_msp_gpu_total*.1))
_msp_gpu_uuid = getattr(_msp_gpu_properties, 'uuid', None)
_msp_gpu_receipt.update({
    'device_name': _msp_gpu_properties.name,
    'device_uuid': str(_msp_gpu_uuid) if _msp_gpu_uuid is not None else None,
    'cuda_compute_capability': [_msp_gpu_properties.major, _msp_gpu_properties.minor],
    'total_memory_bytes': _msp_gpu_total,
    'free_memory_bytes_before_model': _msp_gpu_free,
    'memory_margin_reference_bytes': _msp_gpu_margin,
    'free_meets_reference_margin': _msp_gpu_free >= _msp_gpu_margin,
    'same_cgroup_membership_text_as_host': _msp_gpu_receipt['actual_cgroup_membership'] == _msp_gpu_receipt['host_cgroup_membership'],
    'torch_version': _msp_gpu_torch.__version__,
    'preflight_passed': _msp_gpu_free >= _msp_gpu_margin,
})
_msp_gpu_path.write_text(_msp_gpu_json.dumps(_msp_gpu_receipt, indent=2)+'\\n')
if not _msp_gpu_receipt['preflight_passed']:
    raise RuntimeError('allocated cold GPU process lacks the required free-memory reference margin')
'''.replace('$HOST_CGROUP', repr(host_cgroup))
    return 'exec('+repr(source)+'); '


def commands(config):
    """Only construct plans and rootfs mountpoints; never implicitly start work."""
    config=settings.expand(config)
    output=validate(config)
    gpu_context = slurm_gpu_context() if config.get('use_slurm_gpu') is True else None
    editor_seconds, editor_forwards = settings.editor_budget()
    output.mkdir(parents=True,exist_ok=True)
    plans=[]
    for stage in ('generation','evaluation'):
        destination=output/stage
        mounts=[tuple(pair) for pair in config['runtime_mounts']]
        mounts += [(str(CHECK_DIR/name),'/tools/harness/'+name) for name in GENERIC_TOOLS]
        if config.get('phase_a_state_audit') is True:
            mounts += [(str(CHECK_DIR/'phase_a_state_audit.py'), '/tools/harness/phase_a_state_audit.py')]
        mounts += [(config['adapter_source'],'/tools/task_adapter.py'),
                   (config['model_source'],'/original/source'),
                   (config['checkpoint'],'/original/checkpoint'),
                   (config['calibration'],'/data/calibration'),
                   (config['candidate'],'/candidate/apply_patch.py')]
        mounts += [tuple(pair) for pair in config.get('checkpoint_mounts', [])]
        if stage=='evaluation':
            mounts += [(config['evaluation_inputs'],'/data/evaluation_inputs')]
        # Top-level aliases preserve the shared public tool import conventions.
        mounts += [(str(CHECK_DIR/name),'/tools/'+name)
                   for name in ('probe_tools.py','nullspace_solver.py')]
        if config.get('modelsplice_gate') is True:
            mounts.append((str(MODELSPLICE_GATING), '/tools/modelsplice_gating.py'))
        deadline=time.time()+config['stage_timeout_seconds']
        bootstrap = (
            'import runpy, sys; '
            + (f'import random, numpy as np, torch; random.seed({config["seed"]!r}); '
               f'np.random.seed({config["seed"] % (2**32)!r}); torch.manual_seed({config["seed"]!r}); '
               'torch.set_num_threads(1); torch.set_num_interop_threads(1); ' if 'seed' in config else '')
            + (gpu_preflight_bootstrap(gpu_context['host_cgroup_membership']) if gpu_context is not None else '')
            + 'sys.path[:0] = ["/tools", "/original/source"]; '
            'runpy.run_module("harness.cold_worker", run_name="__main__", alter_sys=True)'
        )
        argv=['-B','-c',bootstrap,'--stage',stage,'--method',config['method'],
              '--candidate','/candidate','--checkpoint','/original/checkpoint',
              '--calibration','/data/calibration','--output','/output',
              '--remaining-forwards',str(config['forward_limit']),
              '--deadline-unix',str(deadline),'--host-netns',os.readlink('/proc/self/ns/net'),
              '--editor-wallclock-seconds',str(editor_seconds),
              '--editor-forward-limit',str(editor_forwards)]
        if stage=='evaluation':
            argv += ['--evaluation','/data/evaluation_inputs']
        if config.get('phase_a_state_audit') is True:
            argv += ['--phase-a-state-audit']
        if config['scope'] == 'formal_blind' or config.get('require_solver_receipt') is True:
            argv += ['--require-solver-receipt']
        gpu_options = {'use_slurm_gpu': True} if gpu_context is not None else {}
        command,environment=apptainer_command(config['python'],mounts,destination,argv,
                                              root=output/(stage+'_rootfs'), **gpu_options)
        plan={'stage':stage,'command':command,'environment':environment,
              'output':str(destination),'scope':config['scope'],
              'calibration_targets_visible':True,
              'non_calibration_targets_visible':False,
              'generated_weights_mounted':False}
        if gpu_context is not None:
            plan['slurm_gpu_context'] = gpu_context
            plan['allocated_gpu_runtime_preflight_path'] = str(destination/'gpu_runtime_preflight.json')
        write(output/(stage+'_command.json'),plan)
        plans.append(plan)
    return plans


def run(config):
    from .runtime_limits import verify_slurm_limits
    # Returns a receipt marked unverified when sandbox.verify_slurm_limits is false.
    limits=verify_slurm_limits()
    config=settings.expand(config)
    output=validate(config)
    plans=commands(config)
    completed=[]
    for plan in plans:
        # Recompute deadline at real stage start, after previous source replay.
        command=list(plan['command'])
        index=command.index('--deadline-unix')+1
        command[index]=str(time.time()+config['stage_timeout_seconds'])
        plan['command']=command
        write(output/(plan['stage']+'_command.json'),plan)
        with (output/(plan['stage']+'_stdout.log')).open('w') as stdout:
            with (output/(plan['stage']+'_stderr.log')).open('w') as stderr:
                result=subprocess.run(command,env=plan['environment'],stdout=stdout,stderr=stderr,
                                      timeout=config['stage_timeout_seconds'],check=False)
        row={'stage':plan['stage'],'exit_code':result.returncode,'audit_path':str(Path(plan['output'])/'audit.json')}
        completed.append(row)
        write(output/'cold_execution_status.json',{'limits':limits,'stages':completed,
              'both_stages_complete':len(completed)==2 and all(r['exit_code']==0 for r in completed),
              'scope':config['scope'],'formal_blind_result':False})
        if result.returncode:
            raise RuntimeError('cold '+plan['stage']+' failed; see original stage logs')
        receipt=read(row['audit_path'])
        if receipt['runtime']['runtime_pass'] is not True:
            raise RuntimeError('cold stage did not pass zero-gradient runtime audit')
    return completed


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    config=read(args.config)
    commands(config) if args.prepare_only else run(config)


if __name__=='__main__':
    main()
