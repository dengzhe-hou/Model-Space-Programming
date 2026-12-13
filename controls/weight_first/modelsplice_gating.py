"""ModelSplice calibration-only intervention ordering."""
from dataclasses import dataclass


@dataclass(frozen=True)
class WeightEvidence:
    target_pass: bool
    retention_pass: bool
    computation_graph_unchanged: bool


def weight_first_route(*, verify_missing_information, trial_weight,
                       restore_original, trial_graft):
    """Check refusal before editing and prefer a dual-gate fixed-graph solve.

    A failed fixed-graph trial must be measured within the shared budget.
    Returning a grafted result says the fixed-graph trial fell short. It says
    nothing about the theoretical expressivity of all possible weights.
    """
    refusal = verify_missing_information()
    if refusal is not None:
        return "refuse", refusal
    candidate, evidence = trial_weight()
    if not isinstance(evidence, WeightEvidence):
        raise TypeError("the weight trial must return measured calibration evidence")
    if not evidence.computation_graph_unchanged:
        raise ValueError("weight-first trial changed the computation graph")
    if evidence.target_pass and evidence.retention_pass:
        return "weight_only", candidate
    restore_original()
    return "graft", trial_graft()
