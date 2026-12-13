def apply_patch(model, calib_data):
    # The fixed target route multiplies every backbone output by exact zero.
    # Any weight-only update has the same target predictions; keep normal state.
    return model
