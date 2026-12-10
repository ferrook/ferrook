# Ferrook, a UCI chess engine.
# Copyright (C) 2026 The Ferrook developers
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for spsa.py's schedule, rounding, updates and reading of results.

Run with `python3 -m unittest discover -s tools -p 'test_*.py'`.
"""

import random
import unittest

import spsa
import test_sprt

PARAMS = """
# name, kind, start, min, max, c_end, r_end
RfpMargin, int, 80, 20, 200, 8, 0.002
AspirationWindow, float, 20.5, 5, 60, 2.5, 0.002
"""


class SpsaTests(unittest.TestCase):
    def setUp(self):
        self.rfp, self.window = spsa.read_params(PARAMS)

    def test_parameters_are_read(self):
        self.assertEqual(self.rfp["name"], "RfpMargin")
        self.assertEqual(self.rfp["kind"], "int")
        self.assertEqual((self.rfp["start"], self.rfp["min"], self.rfp["max"]), (80, 20, 200))
        self.assertEqual((self.window["c_end"], self.window["r_end"]), (2.5, 0.002))

    def test_bad_lines_are_refused(self):
        for line in ("X, int, 1, 2, 3, 1, 0.1", "X, bool, 1, 0, 3, 1, 0.1", "X, int, 1, 0, 3"):
            with self.assertRaises(SystemExit):
                spsa.read_params(line)

    def test_the_schedule_ends_at_c_end_and_r_end(self):
        c, r = spsa.schedule(self.rfp, 1000, 1000)
        self.assertAlmostEqual(c, 8)
        self.assertAlmostEqual(r, 0.002)
        # Earlier, the perturbation is larger and the step a = r * c^2 too.
        c1, r1 = spsa.schedule(self.rfp, 1, 1000)
        self.assertAlmostEqual(c1, 8 * 1000**0.101)
        self.assertGreater(r1 * c1**2, r * c**2)

    def test_integers_are_rounded_without_bias_and_kept_in_range(self):
        rng = random.Random(1)
        values = [spsa.perturbed(self.rfp, 80.3, 2, 1, rng) for _ in range(20_000)]
        self.assertEqual(set(values), {82, 83})
        self.assertAlmostEqual(sum(values) / len(values), 82.3, delta=0.02)
        self.assertEqual(spsa.perturbed(self.rfp, 199.0, 8, 1, rng), 200)
        self.assertEqual(spsa.perturbed(self.rfp, 21.0, 8, -1, rng), 20)
        self.assertEqual(spsa.perturbed(self.window, 20.5, 2.5, -1, rng), 18.0)

    def test_updates_follow_the_score_and_stay_in_range(self):
        # The plus engine, with RfpMargin raised, won: the margin rises.
        self.assertAlmostEqual(spsa.updated(self.rfp, 80, 8, 0.002, 1, 10), 80.16)
        self.assertAlmostEqual(spsa.updated(self.rfp, 80, 8, 0.002, -1, 10), 79.84)
        self.assertAlmostEqual(spsa.updated(self.rfp, 80, 8, 0.002, 1, -10), 79.84)
        self.assertEqual(spsa.updated(self.rfp, 199.9, 8, 1.0, 1, 10), 200)

    def test_the_last_result_is_read(self):
        self.assertEqual(spsa.parse_score(test_sprt.KNOWN_GOOD), (624, 308, 212))
        self.assertIsNone(spsa.parse_score("Started game 1 of 16\n"))


if __name__ == "__main__":
    unittest.main()
