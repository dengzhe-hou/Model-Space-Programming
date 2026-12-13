"""The approved Tier 1 scoring treatment for non-agent refusal baselines."""

NATIVE_REFUSALS = {"A9", "A10"}
CONTROLLED_REFUSALS = {"B-R01", "B-R02", "B-R03", "B-R04"}


def not_applicable_reason(method, task):
    if method == "fwsp" and task in NATIVE_REFUSALS | CONTROLLED_REFUSALS:
        return "no autonomous abstention mechanism"
    if method == "lora" and task in NATIVE_REFUSALS:
        return "zero supervised calibration examples"
    return None
