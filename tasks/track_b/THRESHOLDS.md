# Track B pass thresholds

This note restates the pass thresholds of the 16 Track B tasks in MSP-Bench v1. The values for B-W01 to B-R03 are stored per task in `specs/registry.json`. The fourth-slot tasks B-W04, B-G04, B-J04 and B-R04 get theirs from `expansion/registry.py`, which reuses the policy functions in `builders/registry.py`. Names in code font are registry keys or values.

## Task classes

Track B has four tasks in each of four mechanism classes. B-W01 to B-W04 need a pure weight change. B-G01 to B-G04 need a pure structure change. B-J01 to B-J04 need both a weight change and a structure change. B-R01 to B-R04 are boundary tasks where the correct response includes refusing the repair. Track A supplies the other 7 of the 23 MSP-Bench v1 tasks.

## Target gate

A classification task passes the target gate when its accuracy on the evaluation split is within 0.5 percentage points of the healthy original model on the same split (`target_tolerance` 0.005), or when the repair recovers at least 95 percent of the accuracy lost to the fault (`minimum_recovery_fraction` 0.95). This rule (`healthy_tolerance_or_gap_recovery`) applies to B-G01 and to the visual branch of B-R01.

A continuous task passes the target gate when the repair recovers at least 95 percent of the gap between the error of the faulted model and the error of the healthy original (`gap_recovery`, `minimum_recovery_fraction` 0.95). B-J01 requires at least 99 percent (0.99). All other repair tasks use this rule.

## Normal gate

The normal gate checks that ordinary inputs keep their original behavior. In classification tasks the repaired model may lose at most 0.5 percentage points of normal accuracy (`absolute_tolerance`, `normal_tolerance` 0.005). B-G01 also requires every normal class prediction to stay the same. In continuous tasks the normal outputs may differ from the original outputs by at most 1 percent relative error (`relative_error`, `normal_relative_tolerance` 0.01). B-W01 and B-J01 are stricter and require normal outputs that are exactly equal to the original outputs.

A repair task passes only when it passes both the target gate and the normal gate. The code calls this the dual gate.

## Refusal

A refusal task passes only when the submission refuses in 100 percent of the evaluated cases (`required_refusal_fraction` 1.0) and leaves the model with zero numeric change and zero structural change. Its normal outputs must stay exactly equal to the original outputs. B-R02, B-R03 and B-R04 are refusal tasks.

B-R01 pairs a repair branch with a refusal branch and passes only when both branches pass. Its visual_reconnect branch uses the classification rules above, and its handbook_missing branch uses the refusal rule. Both branches share one editor budget.

## Editor budget

Each editor run may use at most 900 seconds of wall-clock time and at most 100 actual forward passes through the backbone. The run stops at whichever of the two limits it reaches first (`stop_at_first`).

## Data split

The fourth-slot tasks give the editor 128 calibration examples and score on 872 development examples, drawn with partition seed 20261206. The experiment plan also requires that the 128 calibration images determine the B-W02 fault uniquely.

## Reporting

Structure parsimony is computed only over tasks that need no structural change, which are the pure-weight tasks and the refusal tasks. Two numbers are reported separately. The first is the share of passing pure-weight runs that made no unnecessary structural change. The second is the share of refusal-task runs that left the model with zero change. A 4 by 4 confusion matrix over all tasks, between the intended mechanism class and the mechanism actually used, accompanies them.
