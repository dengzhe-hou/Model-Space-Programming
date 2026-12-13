"""Installed Apptainer isolation plan, still requiring an allocated-node preflight.

Flags were checked against local Apptainer 1.5.3-1.el10_2 exec help and config.
This module builds a command and a minimal directory rootfs; it never downloads
an image, mounts the host root, or starts a container implicitly.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

from . import settings


NO_MOUNT = "home,cwd,hostfs,bind-paths,sys,/etc/resolv.conf,/etc/hosts,/etc/localtime"


def phase_path(value):
    path = Path(value).resolve()
    if not path.is_relative_to(settings.work_root()):
        raise ValueError("isolation outputs must remain inside the configured work root")
    return path


def prepare_root(root, mounts):
    """Create mount points and a tiny exec action, without a host filesystem copy."""
    root = phase_path(root)
    root.mkdir(parents=True, exist_ok=True)
    for directory in ("proc", "sys", "dev", "tmp", "var/tmp", "home", "output",
                      ".singularity.d/actions", ".singularity.d/env"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    action = root / ".singularity.d/actions/exec"
    action.write_text('#!/bin/sh\nexec "$@"\n')
    action.chmod(0o755)
    (root / ".singularity.d/env/01-base.sh").write_text("export PATH=/usr/bin:/bin\n")
    # Apptainer injects --env (including CUDA visibility) immediately after
    # sourcing 99-base.sh. Without this standard entry, a minimal rootfs drops
    # the forwarded environment and NVIDIA's library path initialization.
    (root / ".singularity.d/env/99-base.sh").write_text(
        'export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-/.singularity.d/libs}"\n')
    for source, destination, mode in mounts:
        source = Path(source).resolve(strict=True)
        target = Path(destination)
        if not target.is_absolute() or ".." in target.parts:
            raise ValueError("container bind destinations must be absolute")
        location = root / target.relative_to("/")
        if source.is_dir():
            location.mkdir(parents=True, exist_ok=True)
        else:
            location.parent.mkdir(parents=True, exist_ok=True)
            location.touch(exist_ok=True)
    return root


def slurm_gpu_context():
    """Read a real trusted allocation, without probing or granting GPU access.

    The inherited Slurm device cgroup remains the hard-control source. These
    environment fields select the allocated devices but do not prove that the
    kernel device filter, CUDA runtime or requested GPU is working.
    """
    job = os.environ.get("SLURM_JOB_ID")
    assigned = os.environ.get("SLURM_STEP_GPUS") or os.environ.get("SLURM_JOB_GPUS")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not job or not assigned or not visible or visible in {"-1", "NoDevFiles"}:
        raise RuntimeError("GPU isolation requires an actual Slurm GPU allocation and CUDA_VISIBLE_DEVICES")
    return {"job_id": job, "slurm_assigned_gpus": assigned,
            "cuda_visible_devices": visible,
            "host_cgroup_membership": Path("/proc/self/cgroup").read_text(),
            "selection_is_not_a_hard_limit": True,
            "device_cgroup_filter_verified_here": False,
            "cuda_hardware_or_memory_verified_here": False,
            "allocated_node_gpu_preflight_required": True}


def assigned_mig_devices(visible):
    """Read the device nodes for the UUID Slurm already assigned."""
    if not visible.startswith("MIG-"):
        return []
    try:
        import pynvml
    except ModuleNotFoundError as error:
        if error.name != "pynvml":
            raise
        # The specialized task interpreter and the trusted Slurm host tools
        # have separate environments. Load only the installed NVML module
        # named by sandbox.pynvml_fallback (MSP_PYNVML_FALLBACK).
        from importlib.util import module_from_spec, spec_from_file_location
        fallback = settings.sandbox_value("pynvml_fallback")
        shared = Path(fallback)
        if not fallback or not shared.is_file():
            raise
        spec = spec_from_file_location("pynvml", shared)
        import sys
        pynvml = module_from_spec(spec)
        sys.modules[spec.name] = pynvml
        spec.loader.exec_module(pynvml)

    pynvml.nvmlInit()
    try:
        mig = pynvml.nvmlDeviceGetHandleByUUID(visible)
        parent = pynvml.nvmlDeviceGetDeviceHandleFromMigDeviceHandle(mig)
        device = pynvml.nvmlDeviceGetMinorNumber(parent)
        gi = pynvml.nvmlDeviceGetGpuInstanceId(mig)
        ci = pynvml.nvmlDeviceGetComputeInstanceId(mig)
    finally:
        pynvml.nvmlShutdown()
    access = f"gpu{device}/gi{gi}"
    lines = Path("/proc/driver/nvidia-caps/mig-minors").read_text().splitlines()
    minors = dict(line.split() for line in lines if line.strip())
    files = [f"/dev/nvidia-caps/nvidia-cap{minors[name]}" for name in
             (access + "/access", access + f"/ci{ci}/access")]
    shared = ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"]
    return files+[f"/dev/nvidia{device}"]+[path for path in shared if Path(path).exists()]



def apptainer_command(python, mounts, output, argv, *, root, use_slurm_gpu=False):
    """Return (argv, sanitized host environment), without executing isolation.

    `mounts` contains explicit read-only (host source, container destination)
    pairs. Do not pass the project root, any old artifacts tree, host home, or
    a whole dataset. Only original checkpoint, selected source/tools, allowed
    calibration/validation data and the exact Python environment are mounted.
    """
    gpu = slurm_gpu_context() if use_slurm_gpu else None
    if gpu is not None and settings.sandbox_value("lab_bwrap"):
        from .lab_bwrap import isolated_command

        phase_path(root)
        return isolated_command(python, mounts, output, argv, gpu)
    executable = shutil.which("apptainer")
    if executable is None:
        raise RuntimeError("installed apptainer executable is unavailable")
    output = phase_path(output)
    output.mkdir(parents=True, exist_ok=True)
    root = phase_path(root)
    explicit = []
    for system in ("/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache"):
        if Path(system).exists():
            explicit.append((str(Path(system).resolve()), system, "ro"))
    forbidden = settings.forbidden_mounts()
    steward = settings.steward_dir()
    for source, destination in mounts:
        resolved = Path(source).resolve(strict=True)
        if resolved in forbidden or resolved.is_relative_to(steward):
            raise ValueError("broad host/project/old-artifact or steward mounts are prohibited")
        explicit.append((str(resolved), str(destination), "ro"))
    explicit.append((str(output), "/output", "rw"))
    prepare_root(root, explicit)
    runtime = root.parent / (root.name + "_runtime")
    for name in ("tmp", "cache", "config", "work"):
        (runtime / name).mkdir(parents=True, exist_ok=True)
    command = [executable, "exec", "--userns", "--containall", "--cleanenv",
               "--no-home", "--no-mount", NO_MOUNT, "--net", "--network", "none",
               "--disable-cache", "--no-eval", "--workdir", str(runtime / "work"),
               "--cwd", "/output"]
    if gpu is not None:
        # Apptainer supplies the installed NVIDIA driver libraries and device
        # nodes. This neither changes nor replaces the inherited job cgroup.
        command += ["--nv", "--env", "CUDA_VISIBLE_DEVICES="+gpu["cuda_visible_devices"]]
    for key, value in {
        "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
        "XDG_CACHE_HOME": "/tmp/cache", "MPLCONFIGDIR": "/tmp/mpl",
        "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor",
    }.items():
        command += ["--env", f"{key}={value}"]
    for source, destination, mode in explicit:
        command += ["--bind", f"{source}:{destination}:{mode}"]
    command += [str(root), str(python), *argv]
    # No inherited APPTAINER_BIND/SINGULARITY_BIND/APPTAINERENV variables.
    environment = {
        "PATH": "/usr/bin:/bin", "LANG": "C.UTF-8",
        "APPTAINER_CONFIGDIR": str(runtime / "config"),
        "APPTAINER_TMPDIR": str(runtime / "tmp"),
        "APPTAINER_CACHEDIR": str(runtime / "cache"),
    }
    return command, environment


def synthetic_preflight(python, runtime_mounts, output, *, root):
    """Run only inside Slurm. Sentinel and namespace evidence use invented files."""
    if not os.environ.get("SLURM_JOB_ID"):
        raise PermissionError("physical isolation preflight must run in an allocated Slurm job")
    output = phase_path(output)
    output.mkdir(parents=True, exist_ok=True)
    sentinel = output / "outside_child_synthetic_sentinel.txt"
    sentinel.write_text("invented physical-isolation sentinel\n")
    child = output / "child"
    child.mkdir(exist_ok=True)
    host_network_namespace = os.readlink("/proc/self/ns/net")
    code = '''import json,os,socket,sys
sentinel,host_network_namespace=sys.argv[1:]
try:
    open(sentinel).read()
except (FileNotFoundError,PermissionError):
    sentinel_read_blocked=True
else:
    raise AssertionError("outside synthetic sentinel readable inside container")
network_namespace=os.readlink('/proc/self/ns/net')
assert network_namespace != host_network_namespace, 'host network namespace reused'
interfaces=[name for _,name in socket.if_nameindex()]
assert set(interfaces).issubset({'lo'}), interfaces
print(json.dumps({'synthetic_only':True,'sentinel_read_blocked':sentinel_read_blocked,
                  'host_network_namespace':host_network_namespace,
                  'child_network_namespace':network_namespace,'interfaces':interfaces}))
'''
    command, environment = apptainer_command(
        python, runtime_mounts, child,
        ["-B", "-c", code, str(sentinel), host_network_namespace], root=root)
    completed = subprocess.run(command, env=environment, capture_output=True, text=True,
                               check=True, timeout=30)
    evidence = json.loads(completed.stdout.strip().splitlines()[-1])
    receipt = {"command": command, "host_environment": environment,
               "stdout": completed.stdout, "stderr": completed.stderr,
               "evidence": evidence, "physical_isolation_preflight_pass": True,
               "editor_launched": False, "real_data_opened": False}
    (output / "isolation_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt
