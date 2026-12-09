#!/usr/bin/env python3
# Ferrook, a UCI chess engine.
# Copyright (C) 2026 The Ferrook developers
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tunes Ferrook's search parameters by SPSA, playing games with fastchess.

    tools/spsa.py --commit my-branch --params tune.txt --book UHO_Lichess_4852_v1.epd

Simultaneous perturbation stochastic approximation (Spall 1992, IEEE
Transactions on Automatic Control; CPW, "SPSA") estimates which way each
parameter should move from games between two engines: in each iteration every
parameter gets a random sign, one engine plays with the values moved by +c in
those directions and the other by -c, and after a batch of game pairs every
value moves by r * c * (wins - losses) * sign, wins and losses counted for the
first engine. The perturbation c shrinks with the iteration number k as
k^-0.101 and the step a = r * c^2 as (A + k)^-0.602, Spall's exponents, with
A a tenth of the iterations; each parameter's c and r are chosen to end at its
c_end and r_end. This is the form OpenBench's tuner uses.

The parameter file has one line per parameter, as OpenBench takes it:

    NAME, int, start, min, max, c_end, r_end

Lines starting with # are skipped. The engine is built from `--commit` with
the `tune` feature, which makes every tunable parameter a UCI option. Several
batches run at once on separate cores, each started with the values current
at its start and applied as it ends, so the tuner never waits for a slow
batch.

Everything goes into a run directory: `state.json`, rewritten after each
batch, which `--resume` continues from, and `log.csv`, one line per batch.
"""

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sprt  # noqa: E402  (the same builder and core picker)

ALPHA = 0.602
GAMMA = 0.101
# A run stops after this many batches without a result.
MAX_FAILURES = 10


def main():
    args = parse_args()
    sprt.prepare_platform()
    sprt.add_cargo_to_path()
    # fastchess runs in the run directory.
    fastchess = sprt.program(args.fastchess)
    params = read_params(Path(args.params).read_text())
    if not params:
        sys.exit(f"{args.params} names no parameter")
    if args.resume:
        run = Path(args.resume)
        state = json.loads((run / "state.json").read_text())
    else:
        repo = Path(sprt.git("rev-parse", "--show-toplevel", cwd=Path.cwd()))
        workdir = Path(args.workdir).expanduser()
        cache = workdir / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        commit = sprt.describe(repo, args.commit)
        binary = build_tune(repo, commit["sha"], cache, args.rustflags)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        run = workdir / "spsa" / f"{stamp}-{commit['sha'][:8]}"
        run.mkdir(parents=True)
        state = {
            "commit": commit,
            "binary": str(binary),
            "params": params,
            "values": {p["name"]: float(p["start"]) for p in params},
            "iterations": args.iterations,
            "pairs": args.pairs,
            "tc": args.tc,
            "hash_mib": args.hash,
            "book": str(Path(args.book).resolve()),
            "seed": args.seed if args.seed is not None else random.randrange(2**31),
            "dispatched": 0,
            "completed": 0,
            "games": 0,
            "started": sprt.now(),
        }
        save(run, state)
    if args.cores:
        cores = sorted(sprt.parse_cores(args.cores))
    else:
        cores = sprt.pick_idle_cores(args.idle_cores, sprt.parse_cores(args.avoid or ""))
    groups = [cores[i:i + args.batch_cores] for i in range(0, len(cores), args.batch_cores)]
    groups = [group for group in groups if len(group) == args.batch_cores] or [cores]
    print(f"run {run}: {len(state['params'])} parameters, {state['iterations']} iterations "
          f"of {state['pairs']} pairs, {len(groups)} batches at once on "
          f"{sum(map(len, groups))} cores", flush=True)
    tune(run, state, groups, fastchess)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Tunes Ferrook's search parameters by SPSA, with fastchess.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument("--commit", help="the commit to tune, built with --features tune")
    parser.add_argument("--params", required=True, help="the parameter file")
    parser.add_argument("--book", help="an EPD opening book")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--pairs", type=int, default=8,
                        help="game pairs per iteration (default 8)")
    parser.add_argument("--tc", default="8+0.08", help="time control (default 8+0.08)")
    parser.add_argument("--hash", type=int, default=16, help="MiB per engine (default 16)")
    parser.add_argument("--batch-cores", type=int, default=8,
                        help="cores per batch; batches run side by side (default 8)")
    parser.add_argument("--cores", help="play one game per core on these cores, e.g. 0-7,12")
    parser.add_argument("--idle-cores", type=int,
                        help="play on the N least busy cores (Linux), sampled over 2 s")
    parser.add_argument("--avoid", help="cores --idle-cores must not choose")
    parser.add_argument("--seed", type=int, help="seed of the signs and the openings")
    parser.add_argument("--rustflags", default="-C target-cpu=native")
    parser.add_argument("--fastchess", default="fastchess")
    parser.add_argument("--workdir", default="~/ferrook-sprt",
                        help="holds cache/ (builds) and spsa/ (runs)")
    parser.add_argument("--resume", metavar="RUN_DIR", help="continue a run from its directory")
    args = parser.parse_args()
    if not args.resume and not (args.commit and args.book):
        parser.error("--commit and --book are needed, unless --resume")
    if not args.cores and not args.idle_cores:
        parser.error("give --cores or --idle-cores")
    return args


def read_params(text):
    """The parameters of an OpenBench-style file."""
    params = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 7 or fields[1] not in ("int", "float"):
            sys.exit(f"line {number}: expected NAME, int|float, start, min, max, c_end, r_end")
        name, kind = fields[0], fields[1]
        start, low, high, c_end, r_end = map(float, fields[2:])
        if not low <= start <= high or c_end <= 0 or r_end <= 0:
            sys.exit(f"line {number}: need min <= start <= max and positive c_end, r_end")
        params.append({"name": name, "kind": kind, "start": start, "min": low, "max": high,
                       "c_end": c_end, "r_end": r_end})
    return params


def schedule(param, k, iterations):
    """The perturbation c and the learning rate r of iteration `k` (from 1)."""
    big_a = iterations / 10
    c = param["c_end"] * iterations**GAMMA / k**GAMMA
    a_end = param["r_end"] * param["c_end"] ** 2
    a = a_end * (big_a + iterations) ** ALPHA / (big_a + k) ** ALPHA
    return c, a / c**2


def perturbed(param, value, c, sign, rng):
    """The value one engine plays with: moved by c * sign, kept in range, and
    for an integer rounded up or down with the probabilities that keep its mean."""
    x = min(max(value + c * sign, param["min"]), param["max"])
    if param["kind"] == "float":
        return x
    low = math.floor(x)
    return low + (1 if rng.random() < x - low else 0)


def updated(param, value, c, r, sign, score):
    """The value after a batch in which the plus engine scored `score`, its
    wins less its losses."""
    return min(max(value + r * c * score * sign, param["min"]), param["max"])


def parse_score(text):
    """Wins, losses and draws of the first engine in fastchess's last result."""
    blocks = text.split("Results of ")
    if len(blocks) < 2:
        return None
    match = re.search(r"Games: (\d+), Wins: (\d+), Losses: (\d+), Draws: (\d+)", blocks[-1])
    if not match:
        return None
    games, wins, losses, draws = map(int, match.groups())
    return wins, losses, draws


def build_tune(repo, sha, cache, rustflags):
    """Builds commit `sha` with the `tune` feature, once."""
    key = hashlib.sha256(f"{sha} {rustflags} --features tune".encode()).hexdigest()[:12]
    binary = cache / f"ferrook-tune-{sha[:12]}-{key}{sprt.EXE}"
    if binary.exists():
        return binary
    worktree = cache / "worktree"
    if worktree.exists():
        sprt.git("worktree", "remove", "--force", str(worktree), cwd=repo)
    sprt.git("worktree", "add", "--detach", str(worktree), sha, cwd=repo)
    try:
        env = dict(os.environ, RUSTFLAGS=rustflags, CARGO_TARGET_DIR=str(cache / "target-tune"))
        print(f"building {sha[:12]} with the tune feature ...", flush=True)
        subprocess.run(["cargo", "build", "--quiet", "--release", "--locked", "-p", "ferrook",
                        "--features", "tune"], cwd=worktree, env=env, check=True)
        built = cache / "target-tune" / "release" / f"ferrook{sprt.EXE}"
        binary.write_bytes(built.read_bytes())
        binary.chmod(0o755)
    finally:
        sprt.git("worktree", "remove", "--force", str(worktree), cwd=repo)
    return binary


def save(run, state):
    temporary = run / "state.json.new"
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(run / "state.json")


def tune(run, state, groups, fastchess):
    lock = threading.Lock()
    rng = random.Random(state["seed"] + state["dispatched"])
    log_path = run / "log.csv"
    new_log = not log_path.exists()
    log = open(log_path, "a", newline="")
    writer = csv.writer(log)
    if new_log:
        writer.writerow(["iteration", "wins", "losses", "draws"]
                        + [p["name"] for p in state["params"]])
    # Iterations dispatched before an interruption but never applied are lost.
    state["dispatched"] = state["completed"]

    def worker(cores):
        while True:
            with lock:
                if state["dispatched"] >= state["iterations"]:
                    return
                state["dispatched"] += 1
                k = state["dispatched"]
                plan = []
                for p in state["params"]:
                    c, r = schedule(p, k, state["iterations"])
                    sign = rng.choice((-1, 1))
                    value = state["values"][p["name"]]
                    plan.append((p, c, r, sign, perturbed(p, value, c, sign, rng),
                                 perturbed(p, value, c, -sign, rng)))
            text = play(run, state, k, plan, cores, fastchess)
            score = parse_score(text)
            with lock:
                if score is None:
                    print(f"iteration {k}: no result; see {run / f'batch-{k}.txt'}", flush=True)
                    state["failed"] = state.get("failed", 0) + 1
                    if state["failed"] >= MAX_FAILURES:
                        print(f"{MAX_FAILURES} batches failed: stopping", flush=True)
                        state["dispatched"] = state["iterations"]
                    save(run, state)
                    continue
                for name, failure in sprt.parse_results(text)["failures"].items():
                    totals = state.setdefault("failures", {}).setdefault(
                        name, {"timeouts": 0, "crashes": 0})
                    for kind in totals:
                        totals[kind] += failure[kind]
                wins, losses, draws = score
                for p, c, r, sign, _, _ in plan:
                    name = p["name"]
                    state["values"][name] = updated(p, state["values"][name], c, r, sign,
                                                    wins - losses)
                state["completed"] += 1
                state["games"] += wins + losses + draws
                writer.writerow([k, wins, losses, draws]
                                + [f"{state['values'][p['name']]:.3f}" for p in state["params"]])
                log.flush()
                save(run, state)
                (run / f"batch-{k}.txt").unlink(missing_ok=True)
                batch_log = run / f"fastchess-{k}.log"
                if batch_log.exists() and batch_log.stat().st_size == 0:
                    batch_log.unlink()
                values = ", ".join(f"{p['name']} {state['values'][p['name']]:.2f}"
                                   for p in state["params"])
                print(f"{state['completed']}/{state['iterations']} (+{wins} -{losses} ={draws}): "
                      f"{values}", flush=True)

    threads = [threading.Thread(target=worker, args=(group,)) for group in groups]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    log.close()
    state["finished"] = sprt.now()
    save(run, state)
    for name, totals in sorted(state.get("failures", {}).items()):
        print(f"{name}: lost {totals['timeouts']} games on time, crashed {totals['crashes']}")
    print("final values:")
    for p in state["params"]:
        value = state["values"][p["name"]]
        shown = f"{value:.4f}" if p["kind"] == "float" else f"{round(value)}"
        print(f"{p['name']}, {p['kind']}, {shown}, {p['min']:g}, {p['max']:g}, "
              f"{p['c_end']:g}, {p['r_end']:g}")


def play(run, state, k, plan, cores, fastchess):
    """Plays iteration `k`'s game pairs and returns fastchess's output."""
    def engine(name, which):
        options = [f"option.{p['name']}={values[which]:g}" if p["kind"] == "float"
                   else f"option.{p['name']}={values[which]}"
                   for p, _, _, _, *values in plan]
        return ["-engine", f"cmd={state['binary']}", f"name={name}", *options]

    command = [
        fastchess,
        *engine("plus", 0),
        *engine("minus", 1),
        "-each", f"tc={state['tc']}", f"option.Hash={state['hash_mib']}", "option.Threads=1",
        "-openings", f"file={state['book']}", "format=epd", "order=random",
        "-srand", str(state["seed"] + k),
        "-repeat", "-rounds", str(state["pairs"]),
        "-concurrency", str(len(cores)), "-use-affinity", ",".join(map(str, cores)),
        "-log", f"file={run / f'fastchess-{k}.log'}", "level=warn",
    ]
    output = run / f"batch-{k}.txt"
    with open(output, "w") as out:
        try:
            subprocess.run(command, cwd=run, stdout=out, stderr=subprocess.STDOUT)
        except OSError as error:
            # Counted as a batch without a result.
            out.write(f"could not run fastchess: {error}\n")
    return output.read_text()


if __name__ == "__main__":
    main()
