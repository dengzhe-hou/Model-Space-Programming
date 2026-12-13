"""W02 scorer uses the registered original tensor node through output wrappers."""
from native_w02_adapter import (
    auxiliary_receipt as original_auxiliary,
    backbone,
    identifiers,
    load_calibration,
    load_evaluation_inputs,
    load_original,
    predict,
)
from model import TaskModel


def auxiliary_receipt(model, data):
    # A legal architecture edit may return a wrapper. The original checkpoint
    # module remains inside it, and only that module supplies fixture metadata.
    original = next(module for module in model.modules() if isinstance(module, TaskModel))
    return original_auxiliary(original, data)
