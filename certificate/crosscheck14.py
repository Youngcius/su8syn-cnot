"""A second computation of the mod-two degree of Theorem 2, with exact matrices for the endpoints and sheets.

Appendix B of the manuscript. ``verify14.py`` decides by a parity whether a fixed path returns to the chosen lift;
here the lift is read off matrices instead. Each reachable triple of transported local Pauli lines keeps the first
product ``V_S`` that reached it, ``V_S° = I``. A transition multiplies by ``I + i P_x P_y`` on the left, without the
factor ``1/sqrt(2)``, so that all entries stay Gaussian integers; they are below ``2^14`` in size and therefore exact
in double precision, which the program checks after every product. For a transition ``W`` from ``V_S`` to ``S'``,
``V_S'^† W`` is a positive multiple of ``ζ h`` with ``h`` local and ``ζ^8 = 1`` (Lemma 5). A nonzero Pauli
coefficient ``z`` of it lies on a coordinate axis exactly when ``ζ^4 = 1``, the same sheet; otherwise
``|Re z| = |Im z| > 0``.

The field is GF(256) with ``t^8 + t^4 + t^3 + t^2 + 1``, another than in ``verify14.py``, with the same six
basis values ``1, t, ..., t^5``. The degree is read at every fixed point of both sheets: Lemma 7 gives the same
value at each, and it must be 1. Two variations of the circuit serve as controls and must give 0. Each has three
CNOTs in a row on one pair, which with the gates between them make only a two-qubit unitary: 9 dimensions modulo
local gates against the 12 of those steps, so the image has dimension below 54 and the degree is 0.

Python 3 with numpy; about half a minute.
"""

import numpy as np

P1 = [np.eye(2), np.array([[0, 1], [1, 0]]), np.diag([1, -1]), np.array([[0, -1j], [1j, 0]])]  # I, X, Z, Y: 0..3
PAULI = np.array([np.kron(np.kron(P1[v & 3], P1[v >> 2 & 3]), P1[v >> 4]) for v in range(64)]).astype(complex)
LOCAL = ((1, 2, 3), (4, 8, 12), (16, 32, 48))  # X, Z, Y on a (low bits), b and c (high bits)


def mul(a: int, b: int) -> int:
    """Product in GF(256) = F2[t] / (t^8 + t^4 + t^3 + t^2 + 1)."""
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        if a & 256:
            a ^= 0x11D
        b >>= 1
    return r


INVERSE = {a: next(b for b in range(1, 256) if mul(a, b) == 1) for a in range(1, 256)}


def exact(matrix: np.ndarray) -> np.ndarray:
    """Checks that a product has Gaussian integer entries far below 2^53, where floating point is exact."""
    assert np.array_equal(matrix, np.round(matrix)) and np.abs(matrix).max() < 2**40
    return matrix


def coefficients(matrix: np.ndarray) -> np.ndarray:
    """``tr(P_v M)`` for all 64 Pauli strings."""
    return np.einsum("vij,ji->v", PAULI, matrix)


def lines(g: np.ndarray) -> tuple:
    """The sorted labels of ``g P g^†`` for the nine local axes; checks that each is a multiple of a Pauli string."""
    out = []
    for wire in LOCAL:
        found = []
        for v in wire:
            c = coefficients(exact(g @ PAULI[v] @ g.conj().T))
            nonzero = np.flatnonzero(c)
            assert len(nonzero) == 1, "not a Pauli line"
            found.append(int(nonzero[0]))
        out.append(tuple(sorted(found)))
    return tuple(out)


def degree(layout, cuts, every=False):
    """``e F_14`` at the origin, or at every fixed point of both sheets, as a set; also ``e(o)`` and ``F_14(S°, 0)``.

    ``layout`` lists the wire pairs in the order of the construction (matrix order); ``cuts[step] = (wire, labels)``
    restricts the choice on that wire to the two labels, as the plane restrictions of Section III.
    """
    representative, table, moves = {LOCAL: np.eye(8, dtype=complex)}, {(LOCAL, 0): 1}, {}
    for step, (i, k) in enumerate(layout):
        following = {}
        for (state, sheet), value in table.items():
            first, second = [cuts[step][1] if cuts.get(step, (None,))[0] == wire else state[wire] for wire in (i, k)]
            for x in first:
                for y in second:
                    if (state, x, y) not in moves:
                        w = exact((np.eye(8) + 1j * PAULI[x] @ PAULI[y]) @ representative[state])
                        new = lines(w)
                        representative.setdefault(new, w)
                        c = coefficients(exact(representative[new].conj().T @ w))
                        z = c[np.flatnonzero(c)[0]]
                        if z.real == 0 or z.imag == 0:
                            moves[state, x, y] = new, 0
                        else:
                            assert abs(z.real) == abs(z.imag)
                            moves[state, x, y] = new, 1
                    new, other = moves[state, x, y]
                    weight = value
                    for v in first:
                        if v != x:
                            weight = mul(weight, INVERSE[v ^ x])
                    for v in second:
                        if v != y:
                            weight = mul(weight, INVERSE[v ^ y])
                    key = new, sheet ^ other
                    following[key] = following.get(key, 0) ^ weight
        table = following

    def euler(state):  # the labels outside the three triples: the tangent characters at that fixed point
        e = 1
        for v in range(1, 64):
            if all(v not in t for t in state):
                e = mul(e, v)
        return e

    values = {mul(euler(state), table.get((state, sheet), 0)) for state in representative for sheet in (0, 1)}
    origin = mul(euler(LOCAL), table.get((LOCAL, 0), 0))
    return (values if every else {origin}), len(representative), euler(LOCAL), table.get((LOCAL, 0), 0)


AB, BC = (0, 1), (1, 2)
CUTS = {0: (0, (1, 2)), 1: (2, (16, 32))}  # step 1: the a-line in span{X_a, Z_a}; step 2: the c-line in span{X_c, Z_c}

if __name__ == "__main__":
    values, count, euler, origin = degree([AB, BC] * 7, CUTS, every=True)
    print(f"(bc ab)^7: e(o) = {euler}, F_14(S°, 0) = {origin}, product {mul(euler, origin)}")
    print(f"(bc ab)^7: degree at all fixed points of both sheets {sorted(values)}, {count} terminal triples")
    controls = {
        "the same pair three times in a row": [AB, BC] * 2 + [AB, BC, BC, BC] + [AB, BC] * 3,
        "only two CNOTs on wire a": [AB, BC] + [BC] * 6 + [AB] + [BC] * 5,
    }
    failed = values != {1}
    for name, layout in controls.items():
        control = degree(layout, CUTS)[0]
        print(f"control, {name}: degree {sorted(control)}")
        failed |= control != {0}
    if failed:
        raise ArithmeticError("cross-check failed")
