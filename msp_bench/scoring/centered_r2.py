"""Feature-centered R² and healthy-gap recovery for task B-G03.

This is the metric part of the offline B-G03 reevaluation script used for the
paper. matrix, centered_r2, run_toy_checks and the recovery rule are unchanged.
The lab roster, receipt paths and scheduler check of that script are not
included here.

A B-G03 slot passes only when target recovery, normal retention and the
zero-gradient check all pass on both cold splits (calibration and evaluation).
"""

from math import fsum, isclose

import numpy as np

MINIMUM_RECOVERY = 0.95
METRIC = "split-wise feature-centered residual R²"
METRIC_DEFINITION = ("1 - ||center(y - prediction)||² / ||center(y)||²; center independently per feature "
                     "across the observations within a split, and sum squared energies across features")
RECOVERY_DEFINITION = "(candidate_R2 - faulty_R2) / (healthy_R2 - faulty_R2)"


def matrix(x):
    out = np.asarray(x, dtype=np.float64)
    if out.ndim != 2 or not out.size or not np.isfinite(out).all():
        raise ValueError("expected a complete finite rank-two recorded prediction")
    return out


def centered_r2(pred, target):
    """Pooled featurewise-centered residual R² across this exact split."""
    pred, target = matrix(pred), matrix(target)
    if pred.shape != target.shape:
        raise ValueError("recorded prediction and target shapes differ")
    residual = target - pred
    centered_target = target - target.mean(axis=0)
    centered_residual = residual - residual.mean(axis=0)
    denominator = float(np.square(centered_target).sum())
    if denominator <= 0:
        raise ValueError("target split has zero total within-feature variance")
    error = float(np.square(centered_residual).sum())
    primary = 1 - error / denominator

    # Independently center predicted and target columns using scalar arithmetic.
    n = target.shape[0]
    ss, se = 0., 0.
    for truth, fitted in zip(target.T.tolist(), pred.T.tolist(), strict=True):
        mean_true = fsum(truth) / n
        mean_pred = fsum(fitted) / n
        ss += fsum((v - mean_true)**2 for v in truth)
        se += fsum(((t - mean_true) - (f - mean_pred))**2
                   for t, f in zip(truth, fitted, strict=True))
    independent = 1 - se / ss
    if not isclose(primary, independent, rel_tol=1e-11, abs_tol=1e-11):
        raise ArithmeticError("centered R² failed independent scalar recomputation")
    return primary


def run_toy_checks():
    y = np.array([[20000., -80.], [20001., -82.], [20003., -78.]])
    p = np.repeat([[800., 70.]], len(y), axis=0)
    for output, expected in ((p, 0.), (y, 1.), (y + [100., -200.], 1.)):
        assert isclose(centered_r2(output, y), expected, rel_tol=0., abs_tol=1e-12)


def gap_recovery(actual_r2, fault_r2, healthy_r2):
    """Fraction of the healthy-minus-faulty R² gap that the candidate recovers."""
    gap = healthy_r2 - fault_r2
    if gap <= 0:
        raise ValueError("measured healthy original should improve on faulty original")
    recovery = (actual_r2 - fault_r2) / gap
    return recovery, recovery >= MINIMUM_RECOVERY


def score_split(predicted, target, faulty, healthy):
    """Target-recovery gate on one split.

    predicted, faulty and healthy are the target-record predictions of the
    candidate, the faulty original and the healthy original. target holds the
    true values for the same records in the same order.
    """
    predicted, target = matrix(predicted), matrix(target)
    actual_r2 = centered_r2(predicted, target)
    fault_r2 = centered_r2(faulty, target)
    healthy_r2 = centered_r2(healthy, target)
    recovery, passed = gap_recovery(actual_r2, fault_r2, healthy_r2)
    return {"target_records": target.shape[0], "target_dimensions": target.shape[1],
            "centered_r2": actual_r2, "fault_centered_r2": fault_r2, "healthy_centered_r2": healthy_r2,
            "minimum_recovery_fraction": MINIMUM_RECOVERY, "healthy_gap_recovery": recovery,
            "target_recovery": passed}


if __name__ == "__main__":
    run_toy_checks()
    print("centered R² toy checks passed")
