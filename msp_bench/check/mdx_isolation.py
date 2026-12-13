"""Exact-mount MDX bubblewrap path, reused from the completed A9/A10 run.

This is an explicitly recorded provider implementation difference from lab
Apptainer. Network/process namespaces, read-only inputs and original cold
reloads remain mandatory. No fallback to unisolated host execution exists.

This path needs no Slurm. mdx_limits.verify_mdx_limits checks that the process
runs inside the systemd unit named by MSP_MDX_UNIT and that its cgroup CPU and
memory limits do not exceed MSP_MDX_CPU_LIMIT and MSP_MDX_MEMORY_LIMIT.
"""
import os
from pathlib import Path
import pwd

from . import settings
from .mdx_limits import mdx_gpu_context


def isolated_command(python,mounts,output,argv,*,root,use_mdx_gpu=False):
    if not use_mdx_gpu:
        raise ValueError('Only the authorized MDX GPU batch is supported here')
    gpu=mdx_gpu_context()
    bwrap=settings.sandbox_value('bwrap')
    if not bwrap:
        raise RuntimeError('sandbox.bwrap (MSP_BWRAP) must name the bubblewrap executable')
    executable=Path(bwrap).resolve(strict=True)
    output=Path(output).resolve()
    if not output.is_relative_to(settings.work_root()):
        raise ValueError('MDX outputs must remain in the configured work root')
    output.mkdir(parents=True,exist_ok=True)
    command=[str(executable),'--unshare-all','--die-with-parent','--new-session',
             '--clearenv','--proc','/proc','--dev','/dev','--tmpfs','/tmp']
    for source in ('/usr','/bin','/lib','/lib64','/etc/ld.so.cache'):
        if Path(source).exists():command+=['--ro-bind',source,source]
    for source in ('/dev/nvidia0','/dev/nvidiactl','/dev/nvidia-uvm','/dev/nvidia-uvm-tools'):
        if Path(source).exists():command+=['--dev-bind',source,source]
    command+=['--tmpfs','/dev/shm']
    for source in ('/sys/bus/pci','/sys/devices','/sys/class','/sys/module/nvidia','/sys/module/nvidia_uvm'):
        if Path(source).exists():command+=['--ro-bind',source,source]
    forbidden=settings.forbidden_mounts()
    steward=settings.steward_dir()
    for source,destination in mounts:
        resolved=Path(source).resolve(strict=True)
        if resolved in forbidden or resolved.is_relative_to(steward):
            raise ValueError('Whole-project, host or steward mounts are prohibited')
        command+=['--ro-bind',str(resolved),str(destination)]
    command+=['--bind',str(output),'/output','--chdir','/output']
    for key,value in {'PATH':'/usr/bin:/bin','LANG':'C.UTF-8',
        'USER':pwd.getpwuid(os.getuid()).pw_name,'CUDA_VISIBLE_DEVICES':gpu['cuda_visible_devices'],
        'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
        'OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','HF_HUB_OFFLINE':'1',
        'TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
        'TORCHINDUCTOR_CACHE_DIR':'/tmp/torchinductor','XDG_CACHE_HOME':'/tmp/cache',
        'MPLCONFIGDIR':'/tmp/mpl'}.items():
        command+=['--setenv',key,value]
    command += [str(python),*argv]
    return command,{'PATH':'/usr/bin:/bin','LANG':'C.UTF-8'}
