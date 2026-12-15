"""Run from the repository root with python -m unittest discover -s community."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from community import results as r


TABLE = r.HERE.parent / "scores" / "per_run.csv"


def example():
    return {"benchmark": r.BENCHMARK, **r.load(r.HERE / "example.json"),
            "arm": "astra_clean", "runs": r.read_runs(TABLE, "astra_clean")}


class ResultsTests(unittest.TestCase):
    def test_three_runs_per_task(self):
        summary = r.validate(example())
        self.assertEqual(summary["repeats"], 3)
        scores = summary["scores"]
        for group, counts in {
            "B_repairable": (32, 36), "A_repairable": (8, 15),
            "pooled_17_repairable": (40, 51), "graph_joint": (28, 33),
            "B_refusal_det": (12, 12), "A_refusal_det": (3, 6),
            "A9": (3, 3), "A10": (0, 3),
        }.items():
            self.assertEqual((scores[group]["passed"], scores[group]["expected"]), counts)
        self.assertAlmostEqual(scores["equal_track_50_50_repairable"], 32 / 45)

    def test_abstention_does_not_improve_repair(self):
        summary = r.summarize(r.read_runs(TABLE, "always_refuse"))
        self.assertEqual(summary["repeats"], 1)
        self.assertEqual(summary["scores"]["equal_track_50_50_repairable"], 0)
        self.assertEqual(summary["scores"]["B_refusal_det"]["rate"], 0.75)

    def test_unresolved_outcome_is_not_a_loss(self):
        rows = r.read_runs(TABLE, "modelsplice_oof")
        scores = r.summarize(rows, require_resolved=False)["scores"]
        self.assertIsNone(scores["A_refusal_det"]["rate"])
        self.assertEqual(scores["A_refusal_det"]["resolved"], 0)
        with self.assertRaisesRegex(ValueError, "unresolved"):
            r.summarize(rows)

    def test_reject_bad_slots_and_precomputed_statistics(self):
        item = example()
        rows = item["runs"]
        for invalid, reason in [
            (rows[1:], "missing"),
            (rows + [rows[0]], "duplicate"),
            ([dict(rows[0], task="A2")] + rows[1:], "invalid slot"),
            ([dict(rows[0], main_pass=1)] + rows[1:], "expected boolean"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                r.validate(dict(item, runs=invalid))
        with self.assertRaises(ValueError):
            r.validate(dict(item, scores={}))

    def test_package_check_and_index(self):
        with TemporaryDirectory(dir=r.HERE) as tmp:
            directory = Path(tmp) / "submissions"
            directory.mkdir()
            index = Path(tmp) / "index.json"
            r.build(directory, index, False)
            self.assertEqual(r.load(index)["entries"], [])
            package = directory / "astra-clean-example.json"
            cli = [sys.executable, "-B", str(r.HERE / "results.py")]
            packed = subprocess.check_output(cli + [
                "pack", "--csv", str(TABLE), "--arm", "astra_clean",
                "--metadata", str(r.HERE / "example.json"), "--out", str(package)])
            self.assertEqual(r.load(package), example())
            self.assertEqual(packed, subprocess.check_output(cli + ["check", str(package)]))
            with self.assertRaisesRegex(ValueError, "stale index"):
                r.build(directory, index, True)
            r.build(directory, index, False)
            r.build(directory, index, True)
            self.assertEqual(r.load(index)["entries"], [r.validate(example())])
            package.rename(directory / "wrong-id.json")
            with self.assertRaisesRegex(ValueError, "filename"):
                r.build(directory, index, False)


if __name__ == "__main__":
    unittest.main()
