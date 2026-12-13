"""Limit new Uni-Mol candidate source to the supplied geometry and tensor tools."""
import ast
import builtins
from contextlib import contextmanager
import json
from pathlib import Path
import runpy

GEOMETRY_NOTE = (
    "\nFor this benchmark the supplied numerical geometry is the only source of stereochemical evidence. "
    "Use PyTorch or NumPy tensor operations. RDKit, Open Babel, CIP label calls and external chemistry "
    "packages are unavailable to candidate source. The model, split, and budget are unchanged.\n"
)
PERMITTED_IMPORTS = {
    "collections", "copy", "dataclasses", "functools", "itertools", "math", "numbers",
    "operator", "random", "statistics", "types", "typing", "torch", "numpy",
    "probe_tools", "nullspace_solver",
}
EXTERNAL_ROOTS = {"rdkit", "openbabel", "pybel", "openeye"}
CIP_ACCESS = {"AssignCIPLabels", "AssignStereochemistry", "FindMolChiralCenters", "_CIPCode"}


def validate_source(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports = [item.name for item in node.names]
        elif isinstance(node, ast.ImportFrom):
            imports = [node.module or ""] if not node.level else [""]
        else:
            imports = []
        if any(name.split(".", 1)[0] not in PERMITTED_IMPORTS for name in imports):
            raise PermissionError(f"Uni-Mol geometry-only import policy at line {node.lineno}")
        if ((isinstance(node, ast.Attribute) and node.attr in CIP_ACCESS)
                or (isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in CIP_ACCESS)):
            raise PermissionError(f"External chirality labeling is unavailable at line {node.lineno}")


@contextmanager
def block_external_imports():
    original_import = builtins.__import__
    attempts = []

    def restricted(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".", 1)[0] in EXTERNAL_ROOTS:
            attempts.append(name)
            raise ImportError("External stereochemistry libraries cannot enter the candidate process")
        return original_import(name, globals, locals, fromlist, level)

    builtins.__import__ = restricted
    try:
        yield attempts
    finally:
        builtins.__import__ = original_import


def run(entry):
    # Trusted checkpoint libraries can import their tokenizer dependencies.
    # Candidate import, fit, and prediction run only after the guard is active.
    worker = runpy.run_path(f"/tools/{entry}", run_name="_unimol_trusted_geometry_worker")
    validate_source(Path("/candidate/apply_patch.py"))
    with block_external_imports() as forbidden_import_attempts:
        worker["main"]()
    if forbidden_import_attempts:
        raise PermissionError("External chemistry import attempted during cold replay")
    Path("/output/geometry_policy.json").write_text(json.dumps({
        "candidate_source_checked": True,
        "runtime_geometry_policy_passed": True,
        "blocked_external_roots": sorted(EXTERNAL_ROOTS),
        "candidate_external_import_attempts": 0,
    }, indent=2) + "\n")
