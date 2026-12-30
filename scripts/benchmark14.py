"""Measurements of the fourteen-CNOT search and its certificate.

Writes ``results/fourteen.csv``. Defaults as in the manuscript: 200 Haar-random targets, the targets of
``targets.special``, and five draws near the identity and near Toffoli. The columns ``first_side`` and ``second_side``
are the left sides of the inequalities of the certificate, and ``rank`` is the rank of the Jacobian at the solution.
Four and a half minutes with six processes.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from _common import RESULTS, run_all, workers
from su8cx import distance, synthesize14
from su8cx.fourteen import certificate, rank
from targets import NEAR_BASES, haar, near, special

NEAR = {"identity": (1e-2, 1e-3), "Toffoli": (1e-3, 1e-4)}


def run(job: tuple) -> dict:
    kind, name, epsilon, seed, target = job
    start = time.perf_counter()
    result = synthesize14(target, seed=seed)
    middle = time.perf_counter()
    proof = certificate(result)
    end = time.perf_counter()
    circuit = result.circuit()
    return {"kind": kind, "name": name, "epsilon": epsilon, "seed": seed, "cnots": circuit.count_ops()["cx"],
            "starts": result.starts, "error": distance(circuit, target), "seconds": round(middle - start, 4),
            "radius": "" if proof is None else proof[0], "certify_seconds": round(end - middle, 4), "rank": rank(result),
            "first_side": "" if proof is None else proof[2][0],
            "second_side": "" if proof is None else proof[2][1]}  # fmt: skip


def jobs(haar_count: int) -> list[tuple]:
    out = []
    for base, epsilons in NEAR.items():
        for epsilon in epsilons:
            for seed in range(5):
                matrix = near(NEAR_BASES[base], epsilon, np.random.default_rng(200 + seed))
                out.append(("near", base, epsilon, seed, matrix))
    out += [("special", name, "", 0, matrix) for name, matrix in special(0).items()]
    out += [("haar", "", "", k, haar(np.random.default_rng(10_000 + k))) for k in range(haar_count)]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--haar", type=int, default=200, help="number of Haar-random targets")
    parser.add_argument("--processes", type=int, default=workers())
    arguments = parser.parse_args()
    rows = run_all(run, jobs(arguments.haar), RESULTS / "fourteen.csv", arguments.processes)
    for kind in ("haar", "special"):
        some = [r for r in rows if r["kind"] == kind]
        proved = [r for r in some if r["radius"] != ""]
        sides = [max((r[side] for r in proved), default=0) for side in ("first_side", "second_side")]
        print(f"{kind}: ranks {sorted({r['rank'] for r in some})}, {len(proved)} of {len(some)} certified, ", end="")
        print("left sides at most " + " and ".join(f"{x:.1e}" for x in sides))
