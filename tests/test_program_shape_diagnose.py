"""Checks run on source text, without evaluating it."""

import unittest

import torch

from natlife.program_shape_diagnose import coarse, contradictions, predicted
from natlife.program_shape_labels import FIELDS


class Diagnosis(unittest.TestCase):
    def test_reading_of_argument_type(self):
        logits = torch.zeros(len(FIELDS))
        logits[FIELDS.index("arg1.text")] = 3
        self.assertEqual(predicted(logits, "arg1"), "text")
        self.assertEqual(coarse(("tuple", ("num",), ("num",))), "sequence")
        self.assertIsNone(coarse(("unknown",)))

    def test_direct_number_usage(self):
        text = "def solve(n):\n    return [n[i] for i in range(len(n))]"
        self.assertEqual(
            contradictions(text, [("num",)]), (1, {"collection_call_on_number", "index_number"})
        )
        self.assertEqual(contradictions(text, [("list", ("num",))]), (1, set()))

    def test_ignore_rebindings_and_compare_distinct_terms(self):
        text = "def solve(x):\n    x=[x]\n    return len(x)"
        self.assertEqual(contradictions(text, [("num",)]), (1, set()))
        text = "def solve(x,y):\n    return x > y"
        self.assertEqual(contradictions(text, [("num",), ("num",)]), (2, set()))
        self.assertEqual(
            contradictions(text.replace("> y", "> x"), [("num",), ("num",)]),
            (2, {"ordered_self_comparison"}),
        )
