"""Allocated CPU fixtures for actual temporary increment registration events."""
import unittest

import torch
from torch import nn

from core import LoRALinear, recorded_replace


class BindingEventTests(unittest.TestCase):
    def test_zero_delta_merge_does_not_erase_actual_registration_events(self):
        model = nn.Module()
        model.layer = nn.Linear(4, 3, bias=False, dtype=torch.float64)
        original = model.layer
        before = original.weight.detach().clone()
        events = []
        wrapper = LoRALinear(original)
        recorded_replace(model, 'layer', wrapper, events)
        recorded_replace(model, 'layer', wrapper.merge(), events)
        self.assertIs(model.layer, original)
        self.assertTrue(torch.equal(model.layer.weight, before))
        self.assertEqual(len(events), 2)
        self.assertTrue(all(row['numeric_changed'] and row['structure_changed'] for row in events))
        self.assertEqual(events[0]['added_registered_parameter_numel'], 8 * 4 + 3 * 8)
        self.assertEqual(events[1]['removed_registered_parameter_numel'], 8 * 4 + 3 * 8)

    def test_reassigning_identical_original_module_records_no_change(self):
        model = nn.Module()
        model.layer = nn.Linear(4, 3, bias=False)
        events = []
        recorded_replace(model, 'layer', model.layer, events)
        self.assertEqual(len(events), 1)
        self.assertFalse(events[0]['numeric_changed'])
        self.assertFalse(events[0]['structure_changed'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
