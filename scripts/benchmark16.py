"""Measurements of the sixteen-CNOT algorithm on four kinds of targets.

``haar``: Haar-random. ``special``: the gates of ``targets.special``. ``near``: at a distance ``ε`` from the identity,
Toffoli and Fredkin. ``structured``: random products of structured gates, moved by a random distance.

Writes ``results/sixteen.csv``. The defaults are those of the manuscript. About two minutes with six processes.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from _common import RESULTS, run_all, workers
from su8syn import distance, synthesize16
from targets import NEAR_BASES, haar, near, special, structured

EPSILONS = (1e-2, 1e-3, 1e-5, 1e-7, 1e-9, 1e-12)


def run(job: tuple) -> dict:
    kind, name, epsilon, seed, target = job
    start = time.perf_counter()
    try:
        circuit = synthesize16(target, seed=seed)
        cnots, route, error = circuit.count_ops().get("cx", 0), circuit.metadata["route"], distance(circuit, target)
    except RuntimeError:
        cnots, route, error = "", "failed", ""
    seconds = time.perf_counter() - start
    return {"kind": kind, "name": name, "epsilon": epsilon, "seed": seed, "cnots": cnots, "route": route,
            "error": error, "seconds": round(seconds, 4)}  # fmt: skip


def jobs(haar_count: int, draws: int, structured_count: int = 0) -> list[tuple]:
    out = []
    for base, matrix in NEAR_BASES.items():
        for epsilon in EPSILONS:
            for seed in range(draws):
                out.append(("near", base, epsilon, seed, near(matrix, epsilon, np.random.default_rng(100 + seed))))
    out += [("special", name, "", 0, matrix) for name, matrix in special(0).items()]
    out += [("haar", "", "", k, haar(np.random.default_rng(k))) for k in range(haar_count)]
    for k in range(structured_count):
        target, epsilon = structured(np.random.default_rng([20_000, k]))
        out.append(("structured", "", epsilon, k, target))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--haar", type=int, default=2000, help="number of Haar-random targets")
    parser.add_argument("--draws", type=int, default=200, help="targets for each base gate and distance")
    parser.add_argument("--structured", type=int, default=10_000, help="number of structured targets")
    parser.add_argument("--processes", type=int, default=workers())
    arguments = parser.parse_args()
    work = jobs(arguments.haar, arguments.draws, arguments.structured)
    rows = run_all(run, work, RESULTS / "sixteen.csv", arguments.processes)
    print("failed:", sum(row["route"] == "failed" for row in rows))
    print("more than 16 CNOTs:", sum(row["cnots"] != "" and row["cnots"] > 16 for row in rows))
    print("largest error:", max(row["error"] for row in rows if row["error"] != ""))
