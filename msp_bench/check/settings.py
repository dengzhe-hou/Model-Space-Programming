"""Host-side settings for the MSP two-stage check.

Values come from one YAML file and from environment variables. The file is the
path in MSP_CONFIG when that variable is set. Otherwise it is
msp_bench/config.yaml when that file exists, and otherwise the shipped
msp_bench/config.example.yaml. An environment variable listed in ENVIRONMENT
overrides the file value. Relative paths are resolved against the repository
root and a leading ~ is expanded.

Only host-side controller code imports this module. Code that runs inside the
sandbox (cold_worker.py and the modules it imports) receives its values as
command-line arguments, because the sandbox starts with a cleared environment.
"""
from __future__ import annotations

import functools
import os
import re
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(os.environ.get("MSP_REPO_ROOT", PACKAGE_DIR.parent)).expanduser().resolve()

# (section, key) in the YAML file -> environment variable that overrides it.
ENVIRONMENT = {
    ("paths", "lab_root"): "MSP_LAB_ROOT",
    ("paths", "work_root"): "MSP_WORK_ROOT",
    ("paths", "steward_dir"): "MSP_STEWARD_DIR",
    ("paths", "model_root"): "MSP_MODEL_ROOT",
    ("paths", "hf_cache"): "MSP_HF_CACHE",
    ("paths", "torch_hub"): "MSP_TORCH_HUB",
    ("paths", "data_root"): "MSP_DATA_ROOT",
    ("paths", "venv"): "MSP_VENV",
    ("paths", "conda_prefix"): "MSP_CONDA_PREFIX",
    ("agent", "binary"): "MSP_AGENT_BINARY",
    ("sandbox", "verify_slurm_limits"): "MSP_VERIFY_SLURM_LIMITS",
    ("sandbox", "forbidden_mounts"): "MSP_FORBIDDEN_MOUNTS",
    ("sandbox", "lab_bwrap"): "MSP_LAB_BWRAP",
    ("sandbox", "bwrap"): "MSP_BWRAP",
    ("sandbox", "ld_library_path"): "MSP_SANDBOX_LD_LIBRARY_PATH",
    ("sandbox", "pynvml_fallback"): "MSP_PYNVML_FALLBACK",
    ("budget", "editor_wallclock_seconds"): "MSP_EDITOR_WALLCLOCK_SECONDS",
    ("budget", "editor_forward_limit"): "MSP_EDITOR_FORWARD_LIMIT",
}

# ${NAME} placeholders in the templated task configs -> paths.* key.
PLACEHOLDER_PATHS = {
    "MSP_LAB_ROOT": "lab_root", "MSP_WORK_ROOT": "work_root", "MSP_MODEL_ROOT": "model_root",
    "MSP_HF_CACHE": "hf_cache", "MSP_TORCH_HUB": "torch_hub", "MSP_DATA_ROOT": "data_root",
    "MSP_VENV": "venv", "MSP_CONDA_PREFIX": "conda_prefix",
}
_PLACEHOLDER = re.compile(r"\$\{(MSP_[A-Z_]+)\}")


def config_file():
    chosen = os.environ.get("MSP_CONFIG")
    if chosen:
        return Path(chosen).expanduser().resolve(strict=True)
    local = PACKAGE_DIR / "config.yaml"
    return local if local.is_file() else PACKAGE_DIR / "config.example.yaml"


def _convert(raw, current, name):
    """Parse an environment string with the type of the file value."""
    if isinstance(current, bool):
        lowered = raw.strip().lower()
        if lowered in {"1", "true", "yes"}:
            return True
        if lowered in {"0", "false", "no"}:
            return False
        raise ValueError(f"{name} must be true or false")
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, list):
        return [item for item in raw.split(os.pathsep) if item]
    return raw


@functools.lru_cache(maxsize=None)
def settings():
    import yaml

    data = yaml.safe_load(config_file().read_text(encoding="utf-8"))
    for (section, key), name in ENVIRONMENT.items():
        current = data[section][key]
        if name in os.environ:
            data[section][key] = _convert(os.environ[name], current, name)
    return data


def path(key):
    """Resolve one paths.* value against the repository root."""
    value = Path(str(settings()["paths"][key])).expanduser()
    return (value if value.is_absolute() else REPO_ROOT / value).resolve()


def work_root():
    return path("work_root")


def steward_dir():
    return path("steward_dir")


def sandbox_value(key):
    """A sandbox.* string value with ${MSP_*} expanded. Empty means not configured."""
    return expand(str(settings()["sandbox"][key] or ""))


def verify_slurm_limits_enabled():
    value = settings()["sandbox"]["verify_slurm_limits"]
    if type(value) is not bool:
        raise TypeError("sandbox.verify_slurm_limits must be true or false")
    return value


def forbidden_mounts():
    """Host paths that may never be mounted whole into a sandbox.

    The configured list replaces the lab list. The repository root, the lab
    root, the work root and the parent of the work root are always added, so a
    task config cannot mount a whole project tree.
    """
    listed = {Path(expand(str(item))).expanduser().resolve()
              for item in settings()["sandbox"]["forbidden_mounts"]}
    root = work_root()
    return listed | {REPO_ROOT, path("lab_root"), root, root.parent}


def editor_budget():
    """Wall-clock seconds and backbone forwards for candidate source execution."""
    budget = settings()["budget"]
    seconds, forwards = budget["editor_wallclock_seconds"], budget["editor_forward_limit"]
    if type(seconds) is not int or type(forwards) is not int or seconds <= 0 or forwards <= 0:
        raise ValueError("budget.editor_wallclock_seconds and budget.editor_forward_limit must be positive integers")
    return seconds, forwards


def placeholders():
    values = {"MSP_REPO_ROOT": str(REPO_ROOT), "MSP_AGENT_BINARY": str(settings()["agent"]["binary"])}
    values.update({name: str(path(key)) for name, key in PLACEHOLDER_PATHS.items()})
    return values


def expand(value, names=None):
    """Replace ${MSP_*} placeholders in a templated config. Unknown names fail."""
    names = placeholders() if names is None else names
    if isinstance(value, str):
        return _PLACEHOLDER.sub(lambda match: names[match.group(1)], value)
    if isinstance(value, list):
        return [expand(item, names) for item in value]
    if isinstance(value, dict):
        return {key: expand(item, names) for key, item in value.items()}
    return value
