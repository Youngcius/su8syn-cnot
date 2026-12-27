"""All lists of 14 CNOTs without two in a row on one pair."""
from itertools import combinations_with_replacement, product

import numpy as np
from verify14 import M, base, inv, move

PAIRS = ((0, 1), (1, 2), (0, 2))
MUL = np.array(M, dtype=np.uint8)
xor = np.bitwise_xor.reduce

# rows: next state, 1/denominator, x, y for state, pair, choice
index, states, rows = {(base, 0): 0}, [(base, 0)], []
for S, p in states:
    for i, k in PAIRS:
        for x, y in product(S[i], S[k]):
            w = 1
            for own, chosen in ((S[i], x), (S[k], y)):
                for z in own:
                    if z != chosen:
                        w = M[w][inv[z ^ chosen]]
            T = list(S)
            T[i], f = move(S[i], x, y)
            T[k], g = move(S[k], y, x)
            key = tuple(T), p ^ f ^ g
            if key not in index:
                index[key] = len(states)
                states.append(key)
            rows.append((index[key], w, x, y))
rows = np.array(rows).reshape(len(states), 3, 9, 4)
to, weight = rows[..., 0], rows[..., 1].astype(np.uint8)

# tails: sums over steps 4 to 14 back to the origin, by state
tails = {(): np.eye(1, len(states), dtype=np.uint8)[0]}
for _ in range(11):
    tails = {
        (e,) + tail: xor(MUL[G[to[:, e]], weight[:, e]], axis=1)
        for tail, G in tails.items()
        for e in range(3)
        if tail[:1] != (e,)
    }

euler = 1  # the product of the 54 nonlocal labels
for v in range(1, 64):
    if (v & 3 > 0) + (v & 12 > 0) + (v & 48 > 0) > 1:
        euler = M[euler][v]

lists = proved = 0
for head in ((0, 1, 0), (0, 1, 2)):  # steps 1 to 3
    paths = [(0, euler, ())]
    for e in head:
        paths = [(t, M[c][w], z + (x, y))
                 for s, c, z in paths for t, w, x, y in rows[s, e]]
    ends = [s for s, _, _ in paths]
    classes = np.array([
        [M[c][M[z[m]][z[n]]] for _, c, z in paths]
        for m, n in combinations_with_replacement(range(6), 2)])
    for tail, G in tails.items():
        if tail[0] != head[-1]:
            values = xor(MUL[classes, G[ends]], axis=1)
            if values.max() > 1:
                raise ArithmeticError("a value is not 0 or 1")
            lists += 1
            proved += int(values.max())

if __name__ == "__main__":
    print(f"{len(states)} states, {proved} of {lists} lists")
    if (lists, proved) != (4096, 4096):
        raise ArithmeticError("certificate failed")
