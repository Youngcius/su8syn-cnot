"""Measurements of the adaptive search, one run with a fixed seed per target.

``haar``: the first of the Haar-random targets of ``benchmark16.py``. ``special``: the gates of ``targets.special``.
``near``: the first of its targets at a distance ``ε`` from the identity, Toffoli and Fredkin. A target is found if a
circuit with at most 30 CNOTs reaches it to a Frobenius distance of 1e-10; otherwise the number of CNOTs is empty.

Writes ``results/adaptive.csv``. The defaults are those of the manuscript. About ten minutes with six processes.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from _common import RESULTS, run_all, workers
from benchmark16 import EPSILONS
from su8cx import adaptive_synthesize, distance
from targets import NEAR_BASES, haar, near, special


def run(job: tuple) -> dict:
    kind, name, epsilon, seed, target = job
    start = time.perf_counter()
    try:
        circuit = adaptive_synthesize(target, seed=seed)
        cnots, error = circuit.count_ops().get("cx", 0), distance(circuit, target)
    except RuntimeError:
        cnots, error = "", ""
    seconds = time.perf_counter() - start
    return {"kind": kind, "name": name, "epsilon": epsilon, "seed": seed, "cnots": cnots, "error": error,
            "seconds": round(seconds, 4)}  # fmt: skip


def jobs(haar_count: int, draws: int) -> list[tuple]:
    out = [("haar", "", "", k, haar(np.random.default_rng(k))) for k in range(haar_count)]
    out += [("special", name, "", 0, matrix) for name, matrix in special(0).items()]
    for base, matrix in NEAR_BASES.items():
        for epsilon in EPSILONS:
            for seed in range(draws):
                out.append(("near", base, epsilon, seed, near(matrix, epsilon, np.random.default_rng(100 + seed))))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--haar", type=int, default=200, help="number of Haar-random targets")
    parser.add_argument("--draws", type=int, default=20, help="number of targets for each gate and distance")
    parser.add_argument("--processes", type=int, default=workers())
    arguments = parser.parse_args()
    rows = run_all(run, jobs(arguments.haar, arguments.draws), RESULTS / "adaptive.csv", arguments.processes)
    for kind in ("haar", "special", "near"):
        some = [r for r in rows if r["kind"] == kind]
        found, times = [r for r in some if r["cnots"] != ""], [r["seconds"] for r in some]
        print(f"{kind}: {len(found)} of {len(some)} found, {min(r['cnots'] for r in found)} to "
              f"{max(r['cnots'] for r in found)} CNOTs, largest error {max(r['error'] for r in found):.1e}, median "
              f"{np.median(times):.2f} s, most {max(times):.2f} s")  # fmt: skip
