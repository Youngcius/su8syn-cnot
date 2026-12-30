"""Which lists of fourteen CNOTs reach every three-qubit unitary? The last part of Section III of the manuscript.

A list says on which pair of qubits each CNOT acts; single-qubit gates between them are free. The circuits of a list
are the image of a tower ``X`` of dimension 56 under a map ``f`` to a manifold ``Q`` of dimension 54, as in
``verify14.py`` but without the two restrictions to planes. If ``f`` misses a point, the pullback of the point class
of ``Q`` is zero. It is nonzero if its product with some class of degree two is. These classes are spanned by the
products ``z_i z_j`` of the first Stiefel-Whitney classes ``z_1, ..., z_28`` of the lines, two for each CNOT, and each
such number is a sum over fixed paths,

    e(o) * sum over paths that return to o of (label of line i) (label of line j) / d(path),

in the field with 64 elements, where it is 0 or 1. This program computes all 406 numbers for all lists that do not
have three CNOTs in a row on one pair (those that do reach only a set of measure zero). A list is split into two
halves of seven, the sums over both halves are vectors over the states, and the numbers are their products.

Writes ``results/lists14.txt``: one representative, under permutations of the qubits and reversal, of the lists for
which some number is 1. The letters x, y, z are the pairs (0, 1), (1, 2), (0, 2). Needs NumPy. Corollary 1 rests on this
program; for the lists of Theorem 3 alone, ``nonrepeating14.py`` is shorter. The program uses one bit of each number,
which decides between 0 and 1. With ``--check`` it also confirms that all numbers are 0 or 1, as they must be, which
takes about four minutes more.
"""

from __future__ import annotations

import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from verify14 import M as TABLE
from verify14 import base, inv, move

PAIRS = ((0, 1), (1, 2), (0, 2))
HALF = 7
PRODUCT = np.array(TABLE, dtype=np.uint8)


def states():
    """The states ``(S, pi)`` and, for each state, pair and choice of two lines: the next state, weight and labels."""
    index, order, rows = {(base, 0): 0}, [(base, 0)], []

    def weight(triple, x):
        first, second = (x ^ z for z in triple if z != x)
        return inv[TABLE[first][second]]

    for triples, parity in order:
        for i, k in PAIRS:
            for x, y in itertools.product(triples[i], triples[k]):
                new = list(triples)
                new[i], one = move(triples[i], x, y)
                new[k], two = move(triples[k], y, x)
                key = tuple(new), parity ^ one ^ two
                if key not in index:
                    index[key] = len(order)
                    order.append(key)
                rows.append((index[key], TABLE[weight(triples[i], x)][weight(triples[k], y)], x, y))
    rows = np.array(rows).reshape(len(order), 3, 9, 4)
    return rows[..., 0], *(rows[..., j].astype(np.uint8) for j in (1, 2, 3))


NEXT, WEIGHT, X, Y = states()
SIZE = len(NEXT)


def predecessors():
    """For each state, pair and choice of two lines of the state, the state before the step, and the weight there.

    The same two lines lead back, since a turn by +90 or -90 degrees about ``P Q`` differs by an element of ``H``."""
    before, weight = np.empty_like(NEXT), np.empty_like(WEIGHT)
    for pair, c in itertools.product(range(3), range(9)):
        q = NEXT[:, pair, c]
        same = (X[q, pair] == X[:, pair, c, None]) & (Y[q, pair] == Y[:, pair, c, None])
        d = same.argmax(1)
        assert (same.sum(1) == 1).all() and (NEXT[q, pair, d] == np.arange(SIZE)).all()
        before[:, pair, c], weight[:, pair, c] = q, WEIGHT[q, pair, d]
    return before, weight


BEFORE, BEFORE_WEIGHT = predecessors()
LINES = 2 * HALF
SINGLE = [(i,) for i in range(LINES)]
DOUBLE = list(itertools.combinations_with_replacement(range(LINES), 2))
CLASSES = [(), *SINGLE, *DOUBLE]  # products of at most two z of the lines of one half


def half(word: tuple[int, ...], forward: bool) -> np.ndarray:
    """For each class of ``CLASSES`` and state: the sum over the paths of a half that end or start in that state.

    The lines are numbered from the outer end of the half: 0 and 1 belong to the first step, or to the last."""
    source, weight = (BEFORE, BEFORE_WEIGHT) if forward else (NEXT, WEIGHT)
    sums = {(): np.eye(1, SIZE, dtype=np.uint8)[0]}
    for step, pair in enumerate(word):
        new = {}
        for c in range(9):
            q, v, labels = source[:, pair, c], weight[:, pair, c], (X[:, pair, c], Y[:, pair, c])
            for key, values in sums.items():
                moved = PRODUCT[values[q], v]
                allowed = (6, 3, 1)[len(key)]  # so that the degree stays at most two
                for more in ((), (0,), (1,), (0, 0), (0, 1), (1, 1))[:allowed]:
                    term = moved
                    for m in more:
                        term = PRODUCT[term, labels[m]]
                    name = key + tuple(2 * step + m for m in more)
                    new[name] = new[name] ^ term if name in new else term.copy()
        sums = new
    return np.array([sums[key] for key in CLASSES])


def words(length: int) -> list[tuple[int, ...]]:
    """The lists of this length without three equal pairs in a row."""
    every = itertools.product(range(3), repeat=length)
    return [w for w in every if all(len(set(w[j : j + 3])) > 1 for j in range(length - 2))]


def trace(a: int) -> int:
    total = 0
    for _ in range(6):
        total, a = total ^ a, TABLE[a][a]
    return total


def main():
    start = time.perf_counter()
    euler = 1
    for v in range(1, 64):
        if sum(v >> shift & 3 != 0 for shift in (0, 2, 4)) > 1:
            euler = TABLE[euler][v]
    # a number e(o) s in {0, 1} is the trace of kappa s, and the trace of kappa a b is bilinear in the bits of a and b
    kappa = next(k for k in range(64) if trace(TABLE[k][inv[euler]]) == 1)

    def bilinear(k):
        return np.array([[trace(TABLE[k][TABLE[1 << i][1 << j]]) for j in range(6)] for i in range(6)], np.float32)

    # with --check: s is 0 or 1 / e(o) if and only if the traces of k s vanish for the five k of a basis of this space
    others, spanned = [], {0}
    for k in range(1, 64) if "--check" in sys.argv else ():
        if trace(TABLE[k][inv[euler]]) == 0 and k not in spanned:
            others.append(k)
            spanned |= {k ^ v for v in spanned}
    front = [w for w in words(HALF) if w[0] == 0]  # the first pair is (0, 1), by symmetry
    rear = [w[::-1] for w in words(HALF)]  # from the last step on
    with ProcessPoolExecutor(8) as pool:
        left = np.array(list(pool.map(half, front, itertools.repeat(True), chunksize=8)))
        right = np.array(list(pool.map(half, rear, itertools.repeat(False), chunksize=8)))
    halves = f"{len(front)} x {len(rear)} halves"
    print(f"e(o) = {euler}, {SIZE} states, {halves}, {time.perf_counter() - start:.0f} s", flush=True)

    # The six bits of every element, and for the front halves the bits after multiplication by the form. The products
    # below add 6 * 13440 = 80640 zeros and ones, which is exact in single precision, as it is far below 2^24.
    bits = np.array([[a >> i & 1 for i in range(6)] for a in range(64)], dtype=np.float32)
    formed = bits @ bilinear(kappa) % 2
    checks = [bits @ bilinear(k) % 2 for k in others]
    found = np.zeros((len(front), len(rear)), bool)
    count = 0
    for s, two in enumerate(CLASSES):
        b = bits[right[:, s]].reshape(len(rear), -1).T
        for r, one in enumerate(CLASSES):
            if len(one) + len(two) == 2:
                found |= (formed[left[:, r]].reshape(len(front), -1) @ b) % 2 == 1
                for table in checks:
                    if ((table[left[:, r]].reshape(len(front), -1) @ b) % 2).any():
                        raise ArithmeticError("a number is not 0 or 1")
                count += 1
    print(f"{count} classes, {time.perf_counter() - start:.0f} s", flush=True)

    lists, universal = set(), set()
    for (i, u), (j, v) in itertools.product(enumerate(front), enumerate(rear)):
        word = u + v[::-1]
        if len(set(word[HALF - 2 : HALF + 1])) > 1 and len(set(word[HALF - 1 : HALF + 2])) > 1:
            name = representative(word)
            lists.add(name)
            if found[i, j]:
                universal.add(name)
    total, reached = (sum(len(images(w)) for w in group) for group in (lists, universal))
    print(f"lists without three CNOTs in a row on one pair: {total}, in {len(lists)} classes")
    print(f"proved to reach every unitary: {reached}, in {len(universal)} classes, {time.perf_counter() - start:.0f} s")
    out = Path(__file__).resolve().parent.parent / "results" / "lists14.txt"
    out.write_text("\n".join("".join("xyz"[p] for p in w) for w in sorted(universal)) + "\n")


RELABEL = list(itertools.permutations(range(3)))


def images(word):
    return {tuple(p[c] for c in w) for p in RELABEL for w in (word, word[::-1])}


def representative(word):
    return min(images(word))


if __name__ == "__main__":
    main()
