"""Calibration-only fold planning and stitching. No model or dataset loading."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import random

VERSION = "modelsplice-oof-20261209-1"


@dataclass(frozen=True)
class Fold:
    train: tuple
    hold: tuple


def validate_folds(folds, n, groups=None):
    universe = set(range(n))
    seen = Counter()
    if len(folds) < 2 or (groups is not None and len(groups) != n):
        raise ValueError("OOF requires at least two folds on the complete supplied panel")
    for fold in folds:
        train, hold = set(fold.train), set(fold.hold)
        if (not train or not hold or train & hold or train | hold != universe
                or len(train) != len(fold.train) or len(hold) != len(fold.hold)):
            raise ValueError("training and held rows must be nonempty disjoint complements")
        if groups is not None and {groups[i] for i in train} & {groups[i] for i in hold}:
            raise ValueError("a grouping key occurs on both sides of a fold")
        seen.update(hold)
    if seen != Counter(range(n)):
        raise ValueError("every calibration row must be held out exactly once")
    return tuple(folds)


def from_held(held_partitions, n, groups=None):
    result = []
    for partition in held_partitions:
        held = tuple(sorted(partition))
        remaining = set(held)
        result.append(Fold(tuple(i for i in range(n) if i not in remaining), held))
    return validate_folds(result, n, groups)


def split(n, *, k, seed, groups=None, strata=None):
    if not 2 <= k <= n:
        raise ValueError("need at least one supplied row per fold")
    rng = random.Random(seed)
    held = [[] for _ in range(k)]
    if groups is not None:
        if len(groups) != n or any(group is None for group in groups):
            raise ValueError("group keys must be bound to all supplied rows")
        members = defaultdict(list)
        for i, group in enumerate(groups):
            members[group].append(i)
        if len(members) < k:
            raise ValueError("fewer distinct groups than folds")
        blocks = list(members.values())
        rng.shuffle(blocks)
        blocks.sort(key=len, reverse=True)
        for block in blocks:
            min(held, key=len).extend(block)
    else:
        if strata is not None and len(strata) != n:
            raise ValueError("stratification must match the calibration IDs")
        members = defaultdict(list)
        for i, s in enumerate(strata if strata is not None else [None] * n):
            members[s].append(i)
        position = 0
        for block in members.values():
            rng.shuffle(block)
            for i in block:
                held[position % k].append(i)
                position += 1
    return from_held(held, n, groups)


def partition_rows(rows, expected):
    """Return rows in the trusted original ID order, with exact once-only coverage."""
    indexed = {}
    for key, value in rows:
        if key in indexed:
            raise ValueError("duplicate held-out prediction")
        indexed[key] = value
    if len(set(expected)) != len(expected) or set(indexed) != set(expected):
        raise ValueError("held-out predictions do not cover the original calibration manifest")
    return [indexed[key] for key in expected]


def decision(target_pass, retention_pass):
    if type(target_pass) is not bool or type(retention_pass) is not bool:
        raise ValueError("both measured gate values must be booleans")
    lock = target_pass and retention_pass
    return {"stage": "fixed_graph_measured_oof", "protocol": VERSION,
            "target_calibration_pass": target_pass, "normal_calibration_pass": retention_pass,
            "fixed_weight_dual_pass": lock, "graft_allowed": not lock,
            "protocol_eligible": True}


def binary_auc(labels, margins):
    pos = [score for score, label in zip(margins, labels, strict=True) if label == 1]
    neg = [score for score, label in zip(margins, labels, strict=True) if label == 0]
    if not pos or not neg:
        raise ValueError("both calibration classes are required")
    return sum((p > n) + .5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def refusal_eligible(native):
    """Accept an actual audited no-change route, with level of scoring stated.

    Editor-supplied refusal prose is adjudicated by the existing formal
    acceptance and the separate refusal readback. No fake calibration rows.
    """
    execution = native["execution"]
    state = native["state"]
    return (native["exit_code"] == 0 and execution["audit"]["runtime_pass"] is True
            and state["numeric_changed"] is False and state["structure_changed"] is False)
