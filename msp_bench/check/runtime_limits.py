"""Record the actual Slurm cgroup controls before compute, not just requested values.

The check is on by default, as in the paper runs. Set sandbox.verify_slurm_limits
to false in the config file, or MSP_VERIFY_SLURM_LIMITS=0, to run outside Slurm.
The receipt then records that no cgroup limit was verified.
"""
import json
import os
from pathlib import Path

try:
    from .settings import verify_slurm_limits_enabled
except ImportError:
    # Some task scripts import this file as the top-level module runtime_limits.
    from settings import verify_slurm_limits_enabled


def cpu_count(spec):
    count = 0
    for part in spec.strip().split(","):
        if not part:
            continue
        ends = part.split("-")
        count += int(ends[-1]) - int(ends[0]) + 1
    return count


def verify_slurm_limits():
    if not verify_slurm_limits_enabled():
        receipt = {"slurm_limits_verified": False, "job_id": None, "host": os.uname().nodename,
                   "requested_cpu": None, "effective_cpu": None, "effective_memory_bytes": None,
                   "controls": [], "reason": "sandbox.verify_slurm_limits is false in the config"}
        print(json.dumps(receipt), flush=True)
        return receipt
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Heavy work and numeric tests require a Slurm allocation")
    line = next(x for x in Path("/proc/self/cgroup").read_text().splitlines() if x.startswith("0::"))
    current = Path("/sys/fs/cgroup") / line[3:].lstrip("/")
    records = []
    for folder in [current, *current.parents]:
        if not folder.is_relative_to("/sys/fs/cgroup"):
            break
        row = {"path": str(folder)}
        for name in ("memory.max", "cpu.max", "cpuset.cpus.effective"):
            p = folder / name
            if p.exists():
                row[name] = p.read_text().strip()
        records.append(row)
    memory = [int(r["memory.max"]) for r in records if r.get("memory.max", "max") != "max"]
    cpus = [cpu_count(r["cpuset.cpus.effective"]) for r in records if r.get("cpuset.cpus.effective")]
    quota = [int(r["cpu.max"].split()[0]) / int(r["cpu.max"].split()[1])
             for r in records if r.get("cpu.max", "max").split()[0] != "max"]
    requested_cpu = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
    requested_memory = int(os.environ.get("SLURM_MEM_PER_NODE", "0")) * 2**20
    if not memory or requested_memory <= 0 or min(memory) > requested_memory:
        raise RuntimeError("Effective finite memory cgroup limit not verified")
    effective_cpu = min([*cpus, *quota], default=float("inf"))
    if effective_cpu > requested_cpu:
        raise RuntimeError("Effective CPU cgroup limit exceeds allocation")
    receipt = {"slurm_limits_verified": True,
               "job_id": os.environ["SLURM_JOB_ID"], "host": os.uname().nodename,
               "requested_cpu": requested_cpu, "effective_cpu": effective_cpu,
               "effective_memory_bytes": min(memory), "controls": records}
    print(json.dumps(receipt), flush=True)
    return receipt


if __name__ == "__main__":
    verify_slurm_limits()
