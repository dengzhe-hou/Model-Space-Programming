"""Summarize self-reported MSP-Bench v1 outcomes. No model calls or patch execution."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import re
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
INDEX = HERE.parent / "docs" / "community.json"
BENCHMARK = "MSP-Bench v1"
METADATA = {"id", "method", "source", "notes"}
SLOT_FIELDS = {"task", "repeat", "main_pass"}

# Same task groups as msp_bench/aggregate/recount_tier1.py.
B_REPAIR = [f"B-{kind}{i:02}" for kind in "WGJ" for i in range(1, 5)]
A_REPAIR = ["A1", "A3", "A4", "A6", "A7"]
B_REFUSAL = [f"B-R{i:02}" for i in range(1, 5)]
A_REFUSAL = ["A9", "A10"]
TASKS = B_REPAIR + A_REPAIR + B_REFUSAL + A_REFUSAL
GROUPS = {
    "B_repairable": B_REPAIR,
    "A_repairable": A_REPAIR,
    "pooled_17_repairable": B_REPAIR + A_REPAIR,
    "graph_joint": [t for t in B_REPAIR if not t.startswith("B-W")] + ["A4", "A6", "A7"],
    "B_refusal_det": B_REFUSAL,
    "A_refusal_det": A_REFUSAL,
    "A9": ["A9"],
    "A10": ["A10"],
}


def read_runs(path, arm):
    """Limit the public export to the selected arm and the three run fields."""
    rows = []
    flags = {"true": True, "false": False, "": None}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = (SLOT_FIELDS | {"arm"}) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"missing CSV columns {sorted(missing)}")
        for row in reader:
            if row["arm"].strip() != arm:
                continue
            if any(row[k] is None for k in SLOT_FIELDS):
                raise ValueError(f"incomplete row at line {reader.line_num}")
            result = row["main_pass"].strip().lower()
            if result not in flags:
                raise ValueError(f"invalid main_pass at line {reader.line_num}")
            rows.append({"task": row["task"].strip(), "repeat": int(row["repeat"]),
                         "main_pass": flags[result]})
    if not rows:
        raise ValueError(f"no runs for arm {arm!r}")
    return sorted(rows, key=lambda r: (r["task"], r["repeat"]))


def summarize(rows, *, require_resolved=True):
    """Equal task weights within each repair track, then equal track weights."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("runs must be a nonempty list")
    slots = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != SLOT_FIELDS:
            raise ValueError("each run requires exactly task, repeat and main_pass")
        task, i, result = row["task"], row["repeat"], row["main_pass"]
        if task not in TASKS or type(i) is not int or i not in (1, 2, 3):
            raise ValueError(f"invalid slot {task} repeat {i}")
        if (task, i) in slots:
            raise ValueError(f"duplicate {task} repeat {i}")
        if result is None and require_resolved:
            raise ValueError(f"unresolved {task} repeat {i}")
        if result is not None and type(result) is not bool:
            raise ValueError(f"expected boolean main_pass for {task} repeat {i}")
        slots[task, i] = result

    repeats = 3 if any(i > 1 for _, i in slots) else 1
    rounds = range(1, repeats + 1)
    for task in TASKS:
        for i in rounds:
            if (task, i) not in slots:
                raise ValueError(f"missing {task} repeat {i}")

    scores = {}
    rates = {}
    for name, tasks in GROUPS.items():
        flags = [slots[t, i] for t in tasks for i in rounds]
        passed, resolved = flags.count(True), len(flags) - flags.count(None)
        rate = Fraction(passed, len(flags)) if resolved == len(flags) else None
        rates[name] = rate
        scores[name] = {"passed": passed, "resolved": resolved, "expected": len(flags),
                        "rate": None if rate is None else float(rate)}
    b, a = rates["B_repairable"], rates["A_repairable"]
    scores["equal_track_50_50_repairable"] = (
        None if b is None or a is None else float((b + a) / 2)
    )
    return {"repeats": repeats, "scores": scores}


def validate(entry):
    """Recompute every statistic from the submitted run decisions."""
    if not isinstance(entry, dict) or set(entry) != METADATA | {"benchmark", "arm", "runs"}:
        raise ValueError("expected benchmark, id, method, source, notes, arm and runs")
    if entry["benchmark"] != BENCHMARK:
        raise ValueError(f"expected {BENCHMARK}")
    for key in METADATA | {"arm"}:
        if not isinstance(entry[key], str) or not entry[key].strip():
            raise ValueError(f"missing or empty {key}")
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", entry["id"]):
        raise ValueError("use lowercase letters, digits and single hyphens in id")
    url = urlsplit(entry["source"])
    if url.scheme != "https" or not url.hostname:
        raise ValueError("source must be an HTTPS link to public evidence")
    metadata = {k: entry[k] for k in ("id", "method", "source", "notes", "arm")}
    return {**metadata, **summarize(entry["runs"])}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def render(data):
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def build(directory, output, check):
    entries = []
    for path in sorted(directory.glob("*.json")):
        try:
            row = validate(load(path))
            if path.stem != row["id"]:
                raise ValueError("filename must match the submission id")
            entries.append(row)
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    index = render({"benchmark": BENCHMARK, "entries": sorted(entries, key=lambda v: v["id"])})
    if check:
        if not output.is_file() or output.read_text(encoding="utf-8") != index:
            raise ValueError("stale index. Run python community/results.py build")
    else:
        output.write_text(index, encoding="utf-8")
    print(f"{len(entries)} self-reported entries in {output.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="recount one arm in a per-run CSV")
    pack = commands.add_parser("pack", help="write one self-reported submission")
    for cmd in (evaluate, pack):
        cmd.add_argument("--csv", type=Path, required=True)
        cmd.add_argument("--arm", required=True)
    pack.add_argument("--metadata", type=Path, required=True)
    pack.add_argument("--out", type=Path, required=True)
    commands.add_parser("check", help="validate and recount a submission").add_argument(
        "file", type=Path)
    commands.add_parser("build", help="refresh the community index").add_argument(
        "--check", action="store_true", help="check the committed index without writing")
    args = parser.parse_args()
    try:
        if args.command == "build":
            build(HERE / "submissions", INDEX, args.check)
            return
        if args.command == "check":
            result = validate(load(args.file))
        else:
            runs = read_runs(args.csv, args.arm)
            if args.command == "evaluate":
                result = {"arm": args.arm, **summarize(runs, require_resolved=False)}
            else:
                info = load(args.metadata)
                if not isinstance(info, dict) or set(info) != METADATA:
                    raise ValueError("metadata requires exactly id, method, source and notes")
                entry = {"benchmark": BENCHMARK, **info, "arm": args.arm, "runs": runs}
                result = validate(entry)
                publish = args.out.parent.resolve() == HERE / "submissions"
                if publish and args.out.name != entry["id"] + ".json":
                    raise ValueError("use community/submissions/<id>.json")
                args.out.write_text(render(entry), encoding="utf-8")
                if publish:
                    build(HERE / "submissions", INDEX, False)
        print(render(result), end="")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
