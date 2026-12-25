# Ferrook, a UCI chess engine.
# Copyright (C) 2026 The Ferrook developers
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests for sprt.py's reading of fastchess's output.

The outputs below are verbatim from two runs of the pipeline check on
8 December 2026 (fastchess 1.8.3-alpha): a known-good test, in which one
engine lost a game on time, and a known-bad one, whose output holds an
interim report before the final one. Run with
`python3 -m unittest discover -s tools -p 'test_*.py'`.
"""

import argparse
import os
import unittest
from pathlib import Path

import sprt

KNOWN_GOOD = """Results of test-e73853d0 vs base-e73853d0 (8+0.08 - 4+0.04, 1t, 16MB, UHO_Lichess_4852_v1.epd):
Elo: 98.53 +/- 17.80, nElo: 117.63 +/- 20.13
LOS: 100.00 %, DrawRatio: 36.01 %, PairsRatio: 3.31
Games: 1144, Wins: 624, Losses: 308, Draws: 212, Points: 730.0 (63.81 %)
Ptnml(0-2): [35, 50, 206, 126, 155], WL/DD Ratio: 10.44
LLR: 2.94 (100.0%) (-2.94, 2.94) [0.00, 3.00]
--------------------------------------------------
SPRT ([0.00, 3.00]) completed - H1 was accepted

Player: test-e73853d0
  Timeouts: 1
  Crashed: 0

Finished match
Total Time: 00:11:37 (hours:minutes:seconds)
"""

KNOWN_BAD = """Games: 1010, Wins: 266, Losses: 555, Draws: 189, Points: 360.5 (35.69 %)
Ptnml(0-2): [139, 107, 187, 48, 24], WL/DD Ratio: 10.00
LLR: -2.82 (-95.7%) (-2.94, 2.94) [0.00, 3.00]
--------------------------------------------------
--------------------------------------------------
Results of test-e73853d0 vs base-e73853d0 (4+0.04 - 8+0.08, 1t, 16MB, UHO_Lichess_4852_v1.epd):
Elo: -102.47 +/- 18.18, nElo: -125.58 +/- 21.01
LOS: 0.00 %, DrawRatio: 36.76 %, PairsRatio: 0.29
Games: 1050, Wins: 273, Losses: 574, Draws: 203, Points: 374.5 (35.67 %)
Ptnml(0-2): [143, 114, 193, 51, 24], WL/DD Ratio: 9.16
LLR: -2.95 (-100.1%) (-2.94, 2.94) [0.00, 3.00]
--------------------------------------------------
SPRT ([0.00, 3.00]) completed - H0 was accepted
Finished match
Total Time: 00:10:45 (hours:minutes:seconds)
"""


class ReadsFastchessOutput(unittest.TestCase):
    def test_reads_the_final_result_and_the_failures(self):
        found = sprt.parse_results(KNOWN_GOOD)
        self.assertEqual(found["decision"], "H1")
        self.assertEqual((found["elo"], found["elo_error"]), (98.53, 17.80))
        self.assertEqual((found["nelo"], found["nelo_error"]), (117.63, 20.13))
        self.assertEqual((found["games"], found["wins"], found["losses"], found["draws"]),
                         (1144, 624, 308, 212))
        self.assertEqual(found["penta"], [35, 50, 206, 126, 155])
        self.assertEqual((found["llr"], found["llr_bounds"]), (2.94, [-2.94, 2.94]))
        self.assertEqual(found["failures"], {"test-e73853d0": {"timeouts": 1, "crashes": 0}})

    def test_takes_the_last_report(self):
        found = sprt.parse_results(KNOWN_BAD)
        self.assertEqual(found["decision"], "H0")
        self.assertEqual(found["games"], 1050)
        self.assertEqual(found["llr"], -2.95)
        self.assertEqual(found["failures"], {})

    def test_sums_up_in_one_line(self):
        summary = dict(sprt.parse_results(KNOWN_GOOD),
                       sprt={"elo0": 0.0, "elo1": 3.0}, test_tc="8+0.08", base_tc="4+0.04",
                       test={"sha": "e73853d085ba"}, base={"sha": "e73853d085ba"})
        self.assertEqual(
            sprt.verdict(summary),
            "SPRT [0.00, 3.00] nElo at 8+0.08 vs 4+0.04: H1 accepted after 1144 games, "
            "LLR 2.94; Elo +98.53 ± 17.80, nElo +117.63 ± 20.13; "
            "Ptnml [35, 50, 206, 126, 155]; test lost 1 on time, crashed 0; "
            "test e73853d0, base e73853d0")

    def test_names_the_score_that_ended_games(self):
        summary = {"sprt": None, "test_tc": "8+0.08", "base_tc": "8+0.08", "adjudicate": 300}
        self.assertEqual(sprt.verdict(summary),
                         "Fixed games, 8+0.08, games adjudicated at 300: no result")


class EndsDecidedGames(unittest.TestCase):
    def test_only_if_asked(self):
        parser = argparse.ArgumentParser()
        sprt.add_adjudicate(parser)
        self.assertEqual(sprt.early_end(parser.parse_args([]).adjudicate), [])
        for words, score in ((["--adjudicate"], 300), (["--adjudicate", "400"], 400)):
            options = sprt.early_end(parser.parse_args(words).adjudicate)
            self.assertEqual(options[:4],
                             ["-resign", "movecount=3", f"score={score}", "twosided=true"])
            self.assertEqual(options[4:],
                             ["-draw", "movenumber=34", "movecount=8", "score=10"])


class ReadsItsInputs(unittest.TestCase):
    def test_core_lists(self):
        self.assertEqual(sprt.parse_cores("0-3,8, 10-11"), {0, 1, 2, 3, 8, 10, 11})
        self.assertEqual(sprt.parse_cores(""), set())

    def test_bench_lines(self):
        self.assertEqual(sprt.claimed_bench("Subject\n\nBody.\n\nBench: 19182327\n"), 19182327)
        self.assertEqual(sprt.claimed_bench("Bench: 1\nfixup\n\nBench: 2"), 2)
        self.assertIsNone(sprt.claimed_bench("Subject\n\nNo count here."))
        self.assertIsNone(sprt.claimed_bench("Bench: 12 nodes"))

    def test_program_paths(self):
        # fastchess runs in another directory, so a relative path must not
        # stay relative; a bare name is for the PATH to find.
        self.assertEqual(sprt.program("fastchess"), "fastchess")
        self.assertEqual(sprt.program("tools/fastchess"),
                         str((Path.cwd() / "tools" / "fastchess").resolve()))
        # An absolute path stays as it is: /opt/fastchess on POSIX systems,
        # C:\opt\fastchess on Windows, where /opt/fastchess is relative to
        # the current drive.
        absolute = str(Path(Path.cwd().anchor, "opt", "fastchess"))
        self.assertEqual(sprt.program(absolute), absolute)

    @unittest.skipIf(os.name == "nt", "Windows has no such limit")
    def test_open_files(self):
        import resource
        before = resource.getrlimit(resource.RLIMIT_NOFILE)
        try:
            # Room for ten games, then enough for twenty: only raised, never
            # lowered.
            resource.setrlimit(resource.RLIMIT_NOFILE, (220, before[1]))
            sprt.allow_files(20)
            self.assertEqual(resource.getrlimit(resource.RLIMIT_NOFILE)[0], 340)
            sprt.allow_files(1)
            self.assertEqual(resource.getrlimit(resource.RLIMIT_NOFILE)[0], 340)
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, before)


if __name__ == "__main__":
    unittest.main()
