"""Checks of the proof of Theorem 1 and of the bisection of Section II of the manuscript, for each pivot separately.

For every target and pivot a random ``y`` is drawn and the indices of the four points of the curve ``det A = 0`` above
``y`` and above ``y^⊥`` are computed. If the former are ``N``, the latter must be ``3 - N``. Then the bisection runs
once, with no Newton's method and no second draw, and the circuit from its solution is compared with the target.

The targets are Haar random, or at a distance ``ε`` from the identity, Toffoli and Fredkin. Writes
``results/exceptional.csv``. About a minute and a half with eight processes.
"""

from __future__ import annotations

import numpy as np
from _common import RESULTS, run_all, workers
from su8syn import distance
from su8syn.sixteen import PIVOTS, _bisection, _circuit, _index, _orthogonal, _permute, _points, _polish, _random
from targets import NEAR_BASES, haar, near

EPSILONS = (1e-2, 1e-3, 1e-5, 1e-7, 1e-9)


def run(job: tuple) -> dict:
    name, epsilon, seed, pivot = job
    rng = np.random.default_rng([400, seed])
    target = haar(rng) if name == "Haar random" else near(NEAR_BASES[name], epsilon, rng)
    unitary = _permute(target.astype(complex), PIVOTS[pivot])
    rng = np.random.default_rng([500, seed, pivot])
    y, x = _random(rng), _random(rng)
    root = np.sqrt(np.linalg.det(unitary) + 0j)
    here, there = (sorted(_index(point) for point in _points(unitary, v, root)) for v in (y, _orthogonal(y)))
    point = _bisection(unitary, y, np.array([x, _orthogonal(x)]).T)
    row = {"name": name, "epsilon": epsilon, "seed": seed, "pivot": pivot, "indices": " ".join(map(str, here)),
           "opposite": here == sorted(3 - k for k in there),
           "gap": "", "sine": "", "cnots": "", "error": ""}  # fmt: skip
    if point is not None:
        row["gap"], row["sine"] = point.gap(), point.sin.min()
        circuit = _circuit(_polish(point))
        row["cnots"], row["error"] = circuit.count_ops().get("cx", 0), distance(circuit, unitary)
    return row


if __name__ == "__main__":
    jobs = [("Haar random", "", seed, pivot) for seed in range(1000) for pivot in range(3)]
    jobs += [(n, e, seed, pivot) for n in NEAR_BASES for e in EPSILONS for seed in range(100) for pivot in range(3)]
    rows = run_all(run, jobs, RESULTS / "exceptional.csv", workers())
    for name in dict.fromkeys(row["name"] for row in rows):
        group = [row for row in rows if row["name"] == name]
        solved = sum(row["error"] != "" and row["error"] < 1e-10 for row in group)
        equal = sum(len(set(row["indices"].split())) == 1 for row in group)
        print(f"{name}: {len(group)} cases, N to 3 - N: {sum(row['opposite'] for row in group)}, "
              f"all four equal: {equal}, solved by one bisection: {solved}")  # fmt: skip
