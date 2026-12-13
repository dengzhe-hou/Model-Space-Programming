"""Read actual inherited systemd/cgroup controls, never emulate Slurm."""
import json
import os
from pathlib import Path


def verify_mdx_limits():
    if os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('MDX execution must not carry a Slurm job identity')
    unit = os.environ['MSP_MDX_UNIT']
    cpu_budget = int(os.environ['MSP_MDX_CPU_LIMIT'])
    memory_budget = int(os.environ['MSP_MDX_MEMORY_LIMIT'])
    entry = next(x for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    leader = Path('/sys/fs/cgroup') / entry[3:].lstrip('/')
    if unit not in leader.parts:
        raise RuntimeError('Process is outside its recorded MDX systemd unit')
    memory, cpu, controls = [], [], []
    for group in (leader, *leader.parents):
        if not group.is_relative_to('/sys/fs/cgroup'):
            break
        row = {'path': str(group)}
        for name in ('memory.max', 'cpu.max', 'cpuset.cpus.effective'):
            f = group/name
            if f.is_file():
                row[name] = f.read_text().strip()
        if row.get('memory.max', 'max') != 'max':
            memory.append(int(row['memory.max']))
        if row.get('cpu.max', 'max').split()[0] != 'max':
            q, p = row['cpu.max'].split()
            cpu.append(int(q)/int(p))
        controls.append(row)
    if not memory or not cpu or min(memory) > memory_budget or min(cpu) > cpu_budget:
        raise RuntimeError('Finite actual CPU and memory controls do not meet the batch allocation')
    result = {'provider': 'mdx', 'scheduler': 'systemd', 'host': os.uname().nodename,
              'provider_run_id': os.environ['MSP_RUN_ID'], 'unit': unit,
              'effective_cpu': min(cpu), 'effective_memory_bytes': min(memory),
              'controls': controls, 'slurm_identity_used': False}
    print(json.dumps(result), flush=True)
    return result


def mdx_gpu_context():
    verify_mdx_limits()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '0':
        raise RuntimeError('The authorized single-card MDX path must select physical GPU 0')
    return {'provider': 'mdx', 'provider_run_id': os.environ['MSP_RUN_ID'],
            'cuda_visible_devices': '0',
            'host_cgroup_membership': Path('/proc/self/cgroup').read_text(),
            'selection_is_not_a_hard_limit': True,
            'device_cgroup_filter_verified_here': False,
            'allocated_node_gpu_preflight_required': True}
