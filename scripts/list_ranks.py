"""Rank of the derivative of each list of fourteen CNOTs at random angles; the counts in Section III.

Rank 63 is needed to reach a set of positive measure. The derivative is evaluated in double precision at one random
point, the same for all lists. Lists with three CNOTs in a row on one pair are left out, since they have at most 62
parameters. Compares with the lists proved universal by ``certificate/lists14.py``. Takes about half a minute.
"""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"

import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAIRS = {"x": (0, 1), "y": (1, 2), "z": (0, 2)}
PAULI = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
STRINGS = np.array([np.kron(np.kron(a, b), c) for a in PAULI for b in PAULI for c in PAULI])
LOCAL = STRINGS[[16, 32, 48, 4, 8, 12, 1, 2, 3]].reshape(3, 3, 8, 8)  # X, Y, Z on each qubit


def interactions(rng):
    """For each step and pair, ``C = (1 + i A B) / sqrt(2)`` with random axes and ``C^-1 dC`` for their four turns."""

    def unit():
        v = rng.normal(size=3)
        return v / np.linalg.norm(v)

    steps = {}
    for step, (name, (i, k)) in itertools.product(range(14), PAIRS.items()):
        a, b = unit(), unit()
        one, two = np.tensordot(a, LOCAL[i], 1), np.tensordot(b, LOCAL[k], 1)
        c = (np.eye(8) + 1j * one @ two) / np.sqrt(2)
        turns = []
        for axis, qubit, other in ((a, i, two), (b, k, one)):
            first = np.cross(axis, unit())
            for direction in (first, np.cross(axis, first)):
                turns.append(c.conj().T @ (1j * np.tensordot(direction, LOCAL[qubit], 1) @ other) / np.sqrt(2))
        steps[step, name] = c, np.array(turns)
    return steps


STEPS = interactions(np.random.default_rng(5))


def ratio(word: str) -> tuple[int, float]:
    """The rank, and the smallest of the 63 singular values divided by the largest."""
    right, rows = np.eye(8, dtype=complex), [1j * LOCAL.reshape(9, 8, 8)]
    for step in reversed(range(14)):
        c, turns = STEPS[step, word[step]]
        rows.append(right.conj().T @ turns @ right)
        right = c @ right
    derivative = (np.concatenate(rows).reshape(-1, 64) @ STRINGS[1:].conj().reshape(63, 64).T).imag
    s = np.linalg.svd(derivative, compute_uv=False)
    return int((s > 1e-10 * s[0]).sum()), s[62] / s[0]


RELABEL = [str.maketrans("xyz", "".join(p)) for p in itertools.permutations("xyz")]


def images(word: str) -> set[str]:
    """The lists that differ from ``word`` by a permutation of the qubits or by reversal."""
    return {w.translate(table) for table in RELABEL for w in (word, word[::-1])}


def main():
    words = ["x"]
    for _ in range(13):
        words = [w + c for w in words for c in "xyz" if w[-2:] != c + c]
    classes = sorted({w for w in words if w == min(images(w))})
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as pool:
        found = dict(zip(classes, pool.map(ratio, classes, chunksize=500)))
    full = [w for w in classes if found[w][0] == 63]
    low = [w for w in classes if found[w][0] < 63]
    proved = set((ROOT / "results" / "lists14.txt").read_text().split())
    assert proved <= set(full), "a list proved universal has a low rank"
    assert all(w in proved for w in classes if all(a != b for a, b in zip(w, w[1:])))

    def count(group):
        return sum(len(images(w)) for w in group)

    print(f"all lists {3**14}, without three in a row on one pair {count(classes)}")
    print(f"rank 63: {count(full)}, of these proved universal {count(proved)}, undecided {count(full) - count(proved)}")
    print(f"rank below 63: {count(low)}")
    print(f"smallest ratio with rank 63: {min(found[w][1] for w in full):.1e}, largest below: ", end="")
    print(f"{max(found[w][1] for w in low):.1e}")


if __name__ == "__main__":
    main()
