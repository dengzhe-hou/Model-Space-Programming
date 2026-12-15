import unittest

from example import apply_patch, calibration, run
from model import Model


class TestRepair(unittest.TestCase):
    def test_repair_and_negative_controls(self):
        scores = run()
        self.assertEqual(scores["reference"], {
            "recovery": 1.0, "normal_unchanged": True, "passed": True,
        })
        self.assertEqual(scores["original"], {
            "recovery": 0.0, "normal_unchanged": True, "passed": False,
        })
        self.assertEqual(scores["both_weights_changed"], {
            "recovery": 1.0, "normal_unchanged": False, "passed": False,
        })

    def test_readout_depends_on_calibration(self):
        data = calibration()
        data["targets"] = [5, 10, 15]
        repaired = apply_patch(Model(), data)
        self.assertEqual(repaired.positive, 5.0)
        self.assertEqual(repaired.negative, 2.0)
