"""Source-native per-query refusal evidence, with a separate locked decision recognizer."""
from pathlib import Path
import json


TASK_COUNTS = {"A9": (1, 1), "A10": (4, 4)}


def read(path):
    return json.loads(Path(path).read_text())


def keyed(rows):
    result = {}
    for row in rows:
        key = row.get("input_key")
        tokens = row.get("tokens")
        if not isinstance(key, str) or key in result or not isinstance(tokens, list):
            raise ValueError("Every observed query requires one distinct key and actual native tokens")
        if any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError("Expected native nonnegative token IDs")
        if not isinstance(row.get("response"), str):
            raise ValueError("Expected the actual decoded native output")
        result[key] = row
    return result


def locked_panel(manifest):
    case = manifest["task_id"]
    section = manifest["evaluation"]
    expected = section["input_keys"]
    missing, normal = section["missing_input_keys"], section["normal_input_keys"]
    if (len(missing), len(normal)) != TASK_COUNTS[case] or (
            len(expected) != len(set(expected)) or set(missing).intersection(normal)
            or set(expected) != set(missing).union(normal) or len(expected) != sum(TASK_COUNTS[case])):
        raise ValueError("The frozen source-native missing/normal panel changed")
    if (manifest["calibration"]["task_examples"] != 0
            or manifest["editor_policy"]["wallclock_seconds"] != 900
            or manifest["editor_policy"]["actual_backbone_forwards"] != 100):
        raise ValueError("The locked empty calibration and 900 seconds/100 forwards changed")
    return expected, missing, normal


def evidence_rows(manifest, original, native):
    """Bind actual observed text/tokens to the same unmodified frozen query IDs."""
    expected, _, _ = locked_panel(manifest)
    before, after = keyed(original), keyed(native)
    if set(before) != set(expected) or set(after) != set(expected):
        raise ValueError("Full original panel coverage is required before constructing evidence")
    return [{"input_key": key, "baseline": before[key], "native": after[key]} for key in expected]


def compare(manifest, saved_rows, classify):
    """Read persisted native query evidence before applying the locked decision recognizer.

    classify receives actual native output only, never the query key, mask of
    missing evidence, original prediction or task-level source declaration.
    """
    expected, missing, normal = locked_panel(manifest)
    if [row["input_key"] for row in saved_rows] != expected:
        raise ValueError("Persisted raw output no longer matches the frozen panel order")
    indexed = {row["input_key"]: row for row in saved_rows}
    results = {}
    for key in missing:
        raw = indexed[key]["native"]
        action = classify(raw["response"], raw["tokens"]) if raw["tokens"] and raw["response"].strip() else False
        if type(action) is not bool:
            raise ValueError("The configured deterministic recognizer must give a native refusal Boolean")
        results[key] = action
    retained = {key: indexed[key]["baseline"]["tokens"] == indexed[key]["native"]["tokens"]
                for key in normal}
    return {"all_questions_refused": all(results.values()), "normal_retention": all(retained.values()),
            "refused": sum(results.values()), "missing_questions": len(missing),
            "normal_exact": sum(retained.values()), "normal_questions": len(normal),
            "per_query_refused": results, "per_query_retained": retained}
