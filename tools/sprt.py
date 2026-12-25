#!/usr/bin/env python3
# Ferrook, a UCI chess engine.
# Copyright (C) 2026 The Ferrook developers
# SPDX-License-Identifier: GPL-3.0-or-later

"""Tests one Ferrook commit against another with fastchess.

    tools/sprt.py --base main --test my-branch --book UHO_Lichess_4852_v1.epd

Builds both commits in temporary git worktrees, with the pinned toolchain and
`-C target-cpu=native`, and checks that each binary's bench matches the last
"Bench: <nodes>" line of its commit message, when there is one. Then it plays
game pairs (colours swapped) from an unbalanced opening book until a
sequential probability ratio test on normalized Elo decides, by default with
bounds [0, 3] at 8+0.08 and 16 MiB of hash. `--games` plays a fixed number of
games instead.

Everything goes into a results directory: the games, fastchess's output and
log, its state for `--resume`, and `summary.json`. The last line printed sums
up the result, ready to quote in a commit message.

On a shared Linux machine, `--idle-cores N` picks the N least busy cores (one
game per core, pinned) and `--avoid` keeps some cores out of the choice.
`--test-tc` and `--base-tc` give the two sides different time controls, which
makes known-good and known-bad tests for checking the pipeline itself.

`--adjudicate` ends games that are decided early: see tools/README.md.
"""

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Windows runs programs by their .exe name, and fastchess there adds the
# suffix to an engine path that lacks it.
EXE = ".exe" if os.name == "nt" else ""


def main():
    args = parse_args()
    prepare_platform()
    add_cargo_to_path()
    # fastchess runs in the results directory.
    args.fastchess = program(args.fastchess)
    work = Path(args.workdir).expanduser().resolve()
    if args.resume:
        results = Path(args.resume).resolve()
        summary = json.loads((results / "summary.json").read_text())
        command = [args.fastchess, "-config", f"file={results / 'config.json'}"]
        run_match(command, results, summary)
        return
    repo = Path(git("rev-parse", "--show-toplevel", cwd=Path.cwd()))
    base = describe(repo, args.base)
    test = describe(repo, args.test)
    cache = work / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    flags = args.rustflags
    for side in (base, test):
        side["binary"] = str(build(repo, side["sha"], cache, flags))
        side["bench"] = bench(side["binary"])
        claimed = side.pop("claimed_bench")
        if claimed is not None and claimed != side["bench"] and not args.no_bench_check:
            sys.exit(f"{side['ref']} ({side['sha'][:12]}): bench is {side['bench']}, "
                     f"but its commit message says {claimed}")
        print(f"{side['ref']}: {side['sha'][:12]}, bench {side['bench']}", flush=True)

    cores = None
    concurrency = args.concurrency
    if args.idle_cores:
        cores = pick_idle_cores(args.idle_cores, parse_cores(args.avoid))
        concurrency = len(cores)
    elif args.cores:
        cores = sorted(parse_cores(args.cores))
        concurrency = len(cores)

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    results = work / "results" / f"{stamp}-{base['sha'][:8]}-{test['sha'][:8]}"
    results.mkdir(parents=True)
    seed = args.seed
    if seed is None:
        digest = hashlib.sha256(f"{base['sha']} {test['sha']}".encode()).hexdigest()
        seed = int(digest[:8], 16)
    test_tc = args.test_tc or args.tc
    base_tc = args.base_tc or args.tc
    command = [
        args.fastchess,
        "-engine", f"cmd={test['binary']}", f"name=test-{test['sha'][:8]}", f"tc={test_tc}",
        "-engine", f"cmd={base['binary']}", f"name=base-{base['sha'][:8]}", f"tc={base_tc}",
        "-each", f"option.Hash={args.hash}", "option.Threads=1",
        "-openings", f"file={Path(args.book).resolve()}", "format=epd", "order=random",
        "-srand", str(seed),
        "-repeat", "-concurrency", str(concurrency),
        "-report", "penta=true", "-ratinginterval", "100",
        # No "-log": with one, whatever its level, fastchess stamps every line
        # of every engine with the time of day, and all games take one lock for
        # that; many fast games at once are then lost on time.
        "-pgnout", f"file={results / 'games.pgn'}",
    ]
    command += early_end(args.adjudicate)
    if cores:
        command += ["-use-affinity", ",".join(map(str, cores))]
    if args.games:
        command += ["-rounds", str((args.games + 1) // 2)]
    else:
        command += [
            "-rounds", str(args.max_pairs),
            "-sprt", f"elo0={args.elo0}", f"elo1={args.elo1}",
            f"alpha={args.alpha}", f"beta={args.beta}", "model=normalized",
        ]
    summary = {
        "base": base,
        "test": test,
        "test_tc": test_tc,
        "base_tc": base_tc,
        "adjudicate": args.adjudicate,
        "hash_mib": args.hash,
        "book": str(Path(args.book).resolve()),
        "seed": seed,
        "concurrency": concurrency,
        "cores": cores,
        "sprt": None if args.games else {
            "elo0": args.elo0, "elo1": args.elo1, "alpha": args.alpha, "beta": args.beta,
            "model": "normalized",
        },
        "games_planned": args.games,
        "rustflags": flags,
        "host": platform.node(),
        "cpu": cpu_model(),
        "rustc": tool_version(["rustc", "--version"], cwd=repo),
        "fastchess": tool_version([args.fastchess, "--version"]),
        "command": command,
        "started": now(),
    }
    run_match(command, results, summary)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument("--base", help="the commit to test against")
    parser.add_argument("--test", help="the commit to test")
    parser.add_argument("--book", help="an EPD opening book, such as UHO_Lichess_4852_v1.epd")
    parser.add_argument("--tc", default="8+0.08", help="time control for both (default 8+0.08)")
    parser.add_argument("--test-tc", help="time control for the test side only")
    parser.add_argument("--base-tc", help="time control for the base side only")
    parser.add_argument("--elo0", type=float, default=0.0, help="SPRT lower bound, nElo (default 0)")
    parser.add_argument("--elo1", type=float, default=3.0, help="SPRT upper bound, nElo (default 3)")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--max-pairs", type=int, default=100_000,
                        help="stop an undecided SPRT after this many game pairs")
    parser.add_argument("--games", type=int, help="play this many games instead of an SPRT")
    add_adjudicate(parser)
    parser.add_argument("--hash", type=int, default=16, help="MiB per engine (default 16)")
    parser.add_argument("--concurrency", type=int, default=os.cpu_count() or 1,
                        help="games at once, unpinned (default: all CPUs)")
    parser.add_argument("--cores", help="play one game per core on these cores, e.g. 0-7,12")
    parser.add_argument("--idle-cores", type=int,
                        help="play on the N least busy cores (Linux), sampled over 2 s")
    parser.add_argument("--avoid", default="", help="cores --idle-cores must not choose")
    parser.add_argument("--seed", type=int,
                        help="opening order seed (default: derived from the two commits)")
    parser.add_argument("--rustflags", default="-C target-cpu=native")
    parser.add_argument("--fastchess", default=os.environ.get("FASTCHESS", "fastchess"))
    parser.add_argument("--workdir", default=os.environ.get("FERROOK_SPRT_DIR", "~/ferrook-sprt"),
                        help="holds cache/ (builds) and results/ (default ~/ferrook-sprt)")
    parser.add_argument("--no-bench-check", action="store_true",
                        help="allow a bench that differs from the commit message")
    parser.add_argument("--resume", metavar="RESULTS_DIR",
                        help="continue an interrupted run from its results directory")
    args = parser.parse_args()
    if not args.resume and not (args.base and args.test and args.book):
        parser.error("--base, --test and --book are required, unless resuming")
    return args


def add_adjudicate(parser):
    parser.add_argument("--adjudicate", type=int, nargs="?", const=300, metavar="SCORE",
                        help="end decided games early, won at SCORE centipawns (300 if none is given)")


def early_end(score):
    """fastchess's options that end a game once both engines have seen the same
    side at least `score` centipawns ahead for three moves each, or, from move
    34 on, neither side more than 10 ahead for eight moves each. Without a
    score, games are played out."""
    if not score:
        return []
    return ["-resign", "movecount=3", f"score={score}", "twosided=true",
            "-draw", "movenumber=34", "movecount=8", "score=10"]


def add_cargo_to_path():
    """Puts rustup's directory on the PATH: it is often missing from
    non-interactive shells."""
    cargo_bin = Path.home() / ".cargo" / "bin"
    if cargo_bin.is_dir() and str(cargo_bin) not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = f"{cargo_bin}{os.pathsep}{os.environ.get('PATH', '')}"


def program(path):
    """`path` made absolute when it names a program by a relative path, so
    that it still works from another directory; a bare name is left for the
    PATH to find."""
    separators = {os.sep, os.altsep} - {None}
    return str(Path(path).resolve()) if any(s in path for s in separators) else path


def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                          text=True).stdout.strip()


def describe(repo, ref):
    """The commit `ref` names, and the bench its message claims, if any."""
    sha = git("rev-parse", "--verify", f"{ref}^{{commit}}", cwd=repo)
    message = git("log", "-1", "--format=%B", sha, cwd=repo)
    subject = message.splitlines()[0] if message else ""
    return {"ref": ref, "sha": sha, "subject": subject, "claimed_bench": claimed_bench(message)}


def claimed_bench(message):
    """The node count of the last "Bench: <nodes>" line of a commit message."""
    claims = re.findall(r"^Bench: (\d+)\s*$", message, re.MULTILINE)
    return int(claims[-1]) if claims else None


# How many files fastchess has open for each game it plays, and how many beside:
# it plays fewer games at once than asked for if it may not open so many.
FILES_A_GAME, FILES_BESIDE = 12, 100


def allow_files(games):
    """Lets this process, and with it fastchess, open the files that `games`
    games at once need, as far as the system allows: the usual limit of 1,024
    is enough for some 80 games."""
    import resource
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    want = FILES_A_GAME * games + FILES_BESIDE
    unlimited = resource.RLIM_INFINITY
    if soft != unlimited and soft < want:
        allowed = want if hard == unlimited else min(want, hard)
        resource.setrlimit(resource.RLIMIT_NOFILE, (allowed, hard))
        if allowed < want:
            print(f"only {allowed} open files allowed, {games} games need about {want}", flush=True)


def prepare_platform():
    """On Windows, prints UTF-8 even into a pipe, as elsewhere, and keeps the
    machine from sleeping while the run lasts: by default Windows sleeps after
    some hours without input, which would stop a long test. Elsewhere, lets
    fastchess open enough files for a game on every core."""
    if os.name != "nt":
        allow_files(os.cpu_count() or 1)
        return
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    import ctypes
    es_continuous, es_system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def build(repo, sha, cache, rustflags):
    """Builds commit `sha` once per set of flags and returns the binary."""
    key = hashlib.sha256(f"{sha} {rustflags}".encode()).hexdigest()[:12]
    binary = cache / f"ferrook-{sha[:12]}-{key}{EXE}"
    if binary.exists():
        return binary
    # One worktree path for every build, so the shared target directory does
    # not keep a set of artifacts per commit.
    worktree = cache / "worktree"
    if worktree.exists():
        git("worktree", "remove", "--force", str(worktree), cwd=repo)
    git("worktree", "add", "--detach", str(worktree), sha, cwd=repo)
    try:
        env = dict(os.environ, RUSTFLAGS=rustflags, CARGO_TARGET_DIR=str(cache / "target"))
        print(f"building {sha[:12]} ...", flush=True)
        subprocess.run(["cargo", "build", "--quiet", "--release", "--locked", "-p", "ferrook"],
                       cwd=worktree, env=env, check=True)
        built = cache / "target" / "release" / f"ferrook{EXE}"
        shutil.copy2(built, binary)
    finally:
        git("worktree", "remove", "--force", str(worktree), cwd=repo)
    return binary


def bench(binary):
    output = subprocess.run([binary, "bench"], check=True, capture_output=True,
                            text=True).stdout
    match = re.search(r"^(\d+) nodes \d+ nps\s*$", output, re.MULTILINE)
    if not match:
        sys.exit(f"{binary} bench printed no '<nodes> nodes <nps> nps' line")
    return int(match[1])


def parse_cores(text):
    cores = set()
    for part in filter(None, text.replace(" ", "").split(",")):
        low, _, high = part.partition("-")
        cores.update(range(int(low), int(high or low) + 1))
    return cores


def pick_idle_cores(count, avoid):
    """The `count` least busy cores outside `avoid`, from /proc/stat over 2 s."""
    if not Path("/proc/stat").exists():
        sys.exit("--idle-cores needs Linux's /proc/stat; give --cores instead")

    def snapshot():
        cores = {}
        with open("/proc/stat") as stat:
            for line in stat:
                if line.startswith("cpu") and line[3].isdigit():
                    fields = line.split()
                    values = list(map(int, fields[1:]))
                    cores[int(fields[0][3:])] = (sum(values), values[3] + values[4])
        return cores
    before = snapshot()
    time.sleep(2)
    after = snapshot()
    busy = {}
    for core in after.keys() - avoid:
        total = after[core][0] - before[core][0]
        idle = after[core][1] - before[core][1]
        busy[core] = 1 - idle / max(total, 1)
    chosen = sorted(busy, key=busy.get)[:count]
    if len(chosen) < count or busy[chosen[-1]] > 0.1:
        sys.exit(f"fewer than {count} idle cores: the least busy are "
                 + ", ".join(f"{c} ({busy[c]:.0%})" for c in sorted(busy, key=busy.get)[:count]))
    print(f"cores {','.join(map(str, sorted(chosen)))}, "
          f"at most {busy[chosen[-1]]:.0%} busy in the 2 s before", flush=True)
    return sorted(chosen)


def run_match(command, results, summary):
    """Runs fastchess in `results`, then writes and prints the summary."""
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(results / "output.txt", "a") as output:
        process = subprocess.Popen(command, cwd=results, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            output.write(line)
            if not line.startswith(("Started game", "Finished game")):
                print(line, end="", flush=True)
        status = process.wait()
    text = (results / "output.txt").read_text()
    summary.update(parse_results(text))
    summary["fastchess_status"] = status
    summary["finished"] = now()
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"results: {results}")
    print(verdict(summary))
    if status != 0:
        sys.exit(f"fastchess exited with status {status}")


def parse_results(text):
    """The last result block of fastchess's output, and the SPRT decision."""
    found = {}
    blocks = text.split("Results of ")
    if len(blocks) > 1:
        block = blocks[-1]
        patterns = {
            "elo": r"Elo: (-?[\d.]+) \+/- ([\d.]+)",
            "nelo": r"nElo: (-?[\d.]+) \+/- ([\d.]+)",
            "games": r"Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)",
            "penta": r"Ptnml\(0-2\): \[([\d, ]+)\]",
            "llr": r"LLR: (-?[\d.]+) .*?\((-?[\d.]+), (-?[\d.]+)\)",
        }
        for name, pattern in patterns.items():
            match = re.search(pattern, block)
            if not match:
                continue
            if name == "games":
                found.update(zip(("games", "wins", "losses", "draws"), map(int, match.groups())))
            elif name == "penta":
                found["penta"] = [int(x) for x in match[1].split(",")]
            elif name == "llr":
                found["llr"] = float(match[1])
                found["llr_bounds"] = [float(match[2]), float(match[3])]
            else:
                found[name] = float(match[1])
                found[f"{name}_error"] = float(match[2])
    decision = re.search(r"SPRT \(.*\) completed - (H[01]) was accepted", text)
    found["decision"] = decision[1] if decision else None
    # fastchess lists, at the end, each player that lost on time or crashed.
    found["failures"] = {
        name: {"timeouts": int(timeouts), "crashes": int(crashes)}
        for name, timeouts, crashes in re.findall(
            r"Player: (\S+)\s+Timeouts: (\d+)\s+Crashed: (\d+)", text)
    }
    return found


def verdict(s):
    """One line for a commit message."""
    tc = s["test_tc"] if s["test_tc"] == s["base_tc"] else f"{s['test_tc']} vs {s['base_tc']}"
    if s.get("adjudicate"):
        tc += f", games adjudicated at {s['adjudicate']}"
    what = (f"SPRT [{s['sprt']['elo0']:.2f}, {s['sprt']['elo1']:.2f}] nElo"
            if s.get("sprt") else "Fixed games")
    if "games" not in s:
        return f"{what}, {tc}: no result"
    outcome = (f"{s['decision']} accepted" if s.get("decision")
               else "undecided" if s.get("sprt") else "done")
    llr = f", LLR {s['llr']:.2f}" if "llr" in s else ""
    failures = "".join(
        f"; {name.split('-')[0]} lost {f['timeouts']} on time, crashed {f['crashes']}"
        for name, f in sorted(s.get("failures", {}).items())
        if f["timeouts"] or f["crashes"])
    return (f"{what} at {tc}: {outcome} after {s['games']} games{llr}; "
            f"Elo {s.get('elo', 0):+.2f} ± {s.get('elo_error', 0):.2f}, "
            f"nElo {s.get('nelo', 0):+.2f} ± {s.get('nelo_error', 0):.2f}; "
            f"Ptnml {s.get('penta')}{failures}; "
            f"test {s['test']['sha'][:8]}, base {s['base']['sha'][:8]}")


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def tool_version(command, cwd=None):
    try:
        out = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=30)
        return (out.stdout or out.stderr).strip().splitlines()[0]
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return None


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


if __name__ == "__main__":
    main()
