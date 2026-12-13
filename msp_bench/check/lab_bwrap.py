"""The project-tested bubblewrap runtime with the actual lab Slurm device.

Used instead of Apptainer for GPU stages when sandbox.lab_bwrap (MSP_LAB_BWRAP)
names a bubblewrap executable.
"""
import os
from pathlib import Path
import pwd

from . import settings
from .apptainer_isolation import assigned_mig_devices, phase_path


def assigned_full_gpu_devices():
    """Bind the single device the inherited Slurm job cgroup permits."""
    allowed = []
    for path in Path("/dev").glob("nvidia[0-9]*"):
        try:
            descriptor = os.open(path, os.O_RDWR)
        except PermissionError:
            continue
        os.close(descriptor)
        allowed.append(str(path))
    if len(allowed) != 1:
        raise RuntimeError("The Slurm job must allow access to exactly one whole GPU")
    shared = ("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools")
    return allowed + [path for path in shared if Path(path).exists()]


def isolated_command(python, mounts, output, argv, gpu):
    executable = Path(settings.sandbox_value("lab_bwrap")).resolve(strict=True)
    output = phase_path(output)
    output.mkdir(parents=True, exist_ok=True)
    command = [str(executable), "--unshare-user", "--unshare-net", "--unshare-pid",
               "--unshare-ipc", "--unshare-uts", "--die-with-parent", "--new-session",
               "--clearenv", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
               "--tmpfs", "/dev/shm"]
    systems = ("/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache",
               "/sys/bus/pci", "/sys/devices", "/sys/class",
               "/sys/module/nvidia", "/sys/module/nvidia_uvm")
    for path in systems:
        if Path(path).exists():
            command += ["--ro-bind", path, path]
    visible = gpu["cuda_visible_devices"]
    if visible.startswith("MIG-"):
        devices = assigned_mig_devices(visible)
    else:
        devices = assigned_full_gpu_devices()
    for path in devices:
        command += ["--dev-bind", path, path]
    forbidden = settings.forbidden_mounts()
    steward = settings.steward_dir()
    for source, destination in mounts:
        path = Path(source).resolve(strict=True)
        if path in forbidden or path.is_relative_to(steward):
            raise ValueError("Only exact inputs, source and installed runtime may be mounted")
        command += ["--ro-bind", str(path), str(destination)]
    command += ["--bind", str(output), "/output", "--chdir", "/output"]
    environment = {"PATH":"/usr/bin:/bin", "LANG":"C.UTF-8",
        "USER":pwd.getpwuid(os.getuid()).pw_name, "HOME":"/tmp",
        "CUDA_VISIBLE_DEVICES":gpu["cuda_visible_devices"], "PYTHONDONTWRITEBYTECODE":"1",
        "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1", "OPENBLAS_NUM_THREADS":"1",
        "NUMEXPR_NUM_THREADS":"1", "HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1",
        "TOKENIZERS_PARALLELISM":"false", "XDG_CACHE_HOME":"/tmp/cache",
        "TORCHINDUCTOR_CACHE_DIR":"/tmp/torchinductor", "MPLCONFIGDIR":"/tmp/mpl"}
    # sandbox.ld_library_path (MSP_SANDBOX_LD_LIBRARY_PATH). Empty leaves it unset.
    library_path = settings.sandbox_value("ld_library_path")
    if library_path:
        environment["LD_LIBRARY_PATH"] = library_path
    for key, value in environment.items():
        command += ["--setenv", key, value]
    command += ["--", str(python), *argv]
    return command, {"PATH":environment["PATH"], "LANG":environment["LANG"]}

