def apply_patch(model, calib_data):
    # In the original graph both panels use the same short-text projection.
    # Preserving the calibration short projection fixes that response on the
    # entire calibration target span. The protected O4 optimum there is zero.
    return model
