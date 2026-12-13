"""Reuse the zero-gradient, state and solver auditors in an isolated fold worker."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import importlib.util
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from harness import nullspace_solver
from harness.audit_zero_grad import ZeroGradientAudit
from harness.phase_a_state_audit import ModelStateAudit
from harness.solver_writes import SolverWrites

# Eager PyTorch operators can lazily import Dynamo while under TorchDispatch.
# Initialize the trusted runtime before audited source execution.
importlib.import_module("torch._dynamo")


class ForwardBudget:
    def __init__(self, limit, deadline):
        if limit <= 0 or deadline <= time.time():
            raise ValueError("no remaining shared edit budget")
        self.limit = limit
        self.deadline = deadline
        self.calls = 0
        self.exhausted = False

    def check(self):
        if self.exhausted or time.time() >= self.deadline:
            self.exhausted = True
            raise TimeoutError("shared OOF editing deadline exhausted")

    @contextmanager
    def meter(self, backbone):
        def count(_module, _args):
            self.check()
            if self.calls >= self.limit:
                self.exhausted = True
                raise RuntimeError("shared OOF actual backbone forward budget exhausted")
            self.calls += 1

        handle = backbone.register_forward_pre_hook(count)
        try:
            yield
            self.check()
        finally:
            handle.remove()


def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def scope_guard(*paths):
    """Protect the already-loaded full calibration carrier from candidate code.

    Files remain available to the trusted controller, which only activates this
    guard for source import/fit and candidate prediction.
    """
    protected = [Path(p).resolve() for p in paths]
    active = False
    allow = set()

    def protect(event, args):
        if not active or event not in {"open", "os.listdir", "os.scandir"} or not args:
            return
        name = args[0]
        if isinstance(name, (str, bytes)):
            target = Path(os.fsdecode(name)).resolve()
            if target not in allow and any(target.is_relative_to(p) for p in protected):
                raise PermissionError("only the trusted worker can read other rows in the calibration carrier")

    sys.addaudithook(protect)

    @contextmanager
    def only_supplied(allowed=()):
        nonlocal active, allow
        allow = {Path(path).resolve() for path in allowed}
        active = True
        try:
            yield
        finally:
            active = False
            allow.clear()

    return only_supplied


class FoldWriteAudit(SolverWrites):
    def __init__(self, model):
        values = {name: (p, p.detach().cpu()) for name, p in model.named_parameters()}
        values.update({f"buffer:{name}": (b, b.detach().cpu()) for name, b in model.named_buffers()})
        super().__init__(values)

    def verify(self, model):
        base = super().verify(model)
        for name, buffer in model.named_buffers():
            expected = self.expected.get(id(buffer))
            if expected is None or not torch.equal(expected, buffer.detach().cpu()):
                raise ValueError(f"numeric buffer {name} differs from its recorded solver value")
        return {**base, "registered_buffers_verified": True}


@contextmanager
def solver_audit(writer):
    previous_tool = sys.modules.get("nullspace_solver")
    previous_observer = nullspace_solver._assignment_observer
    previous_load = torch.load

    def blocked_load(*_args, **_kwargs):
        raise PermissionError("stored repair weights cannot enter a source trial")

    sys.modules["nullspace_solver"] = nullspace_solver
    nullspace_solver._assignment_observer = writer.write
    torch.load = blocked_load
    try:
        yield
    finally:
        torch.load = previous_load
        nullspace_solver._assignment_observer = previous_observer
        if previous_tool is None:
            sys.modules.pop("nullspace_solver", None)
        else:
            sys.modules["nullspace_solver"] = previous_tool


def module_from_source(source):
    spec = importlib.util.spec_from_file_location("candidate_apply_patch", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixed_fold(*, model, backbone, train, hold, source, budget, guard, predict,
               output, initialize_original=None):
    """Fit strictly on train and return predictions scored by trusted code.

    Each caller supplies a newly loaded original. The optional initializer
    rebuilds a task head from this fold's training data under the same meter.
    """
    audit = ZeroGradientAudit(model, backbone, stage="generation", include_buffers=True)
    with torch.no_grad(), budget.meter(backbone), audit:
        if initialize_original is not None:
            initialize_original(model, train)
        original = predict(model, hold)
        writer = FoldWriteAudit(model)
        state = ModelStateAudit(model)
        with solver_audit(writer):
            with state, output.open("x") as log, redirect_stdout(log), redirect_stderr(log), guard():
                module = module_from_source(source)
                patched = module.apply_patch(model, train)
                if patched is not model:
                    raise ValueError("a fixed-graph trial must return the original model object")
                state.model = patched
            changes = state.compare(patched)
            if changes["structure_changed"] or any(
                changes[kind][key] for kind in ("parameters", "buffers")
                for key in ("registrations_added", "registrations_deleted")
            ):
                return {"fixed_graph": False, "model_state_changes": changes}
            proof = writer.verify(patched)
            if not proof["solver_assignments"]:
                return {"fixed_graph": True, "closed_form_trial": False,
                        "model_state_changes": changes, "solver": proof}
            with guard():
                prediction = predict(patched, hold)
            proof = writer.verify(patched)
    if not audit.receipt["runtime_pass"]:
        raise RuntimeError("fold did not pass the prior zero-gradient runtime auditor")
    return {"fixed_graph": True, "closed_form_trial": True, "model_state_changes": changes,
            "solver": proof, "runtime": audit.receipt, "original": original, "prediction": prediction}
