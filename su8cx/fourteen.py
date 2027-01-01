"""Fourteen CNOTs on a line for any three-qubit unitary: an algorithm that terminates for every target.

The circuit is fixed: ``rz ry rz`` on every qubit, then 14 times a CNOT, on the qubits (1, 2) and
(0, 1) in turns and controlled by qubit 1, with ``ry rz`` on its control and ``ry rx`` on its target
behind it. These are 65 angles, ``W: R^65 -> SU(8)``. Any circuit with these CNOTs has this form up to
a phase, and they reach every unitary up to a phase on the alternating pattern ``(bc, ab)^7`` (with ``a, b, c`` the
qubits 0, 1, 2; see also Dong and Fan, doi:10.5281/zenodo.25332391). Because the topological universality proofs give
no angles, this module finds and certifies them numerically.

1. Search. ``g(x) = |W(x) - V|^2 / 8`` is minimized from random angles by damped Gauss-Newton steps
   with an Armijo condition. A start is given up after a number of steps that grows with the starts.
   One that ends close to the target without reaching it is what happens next to unitaries such as
   the identity, where the Jacobian is singular. The rest is then magnified, solved, and shrunk
   back in steps, each of which starts from the solutions before.
2. Certificate. A contraction argument with 40 digits proves that an exact solution is within a
   stated distance of the angles found. More digits follow from the same contraction.

Why the search ends, with probability one, for every target ``V`` and every accuracy, in exact
arithmetic: ``W`` reaches ``V`` times an eighth root of unity, which is drawn at random as well. For
the right one ``g``, which is analytic, has a zero ``z`` in the cube from which the starts are drawn, as
a turn by 2π only changes the sign of ``W``. By the inequality of Lojasiewicz ``|grad g| >= c g^s`` with
``s < 1`` near ``z``. The damping stays bounded, because ``grad g`` is Lipschitz and a large damping thus
always passes the Armijo test. So the steps have a bounded angle to ``-grad g`` and at least a fixed
multiple of its length. By the Armijo condition ``g`` falls by at least a constant times
``|grad g| |step|``, and the length of all steps together is at most a constant times
``g(start)^(1 - s)``. Hence the iterates of every start in some ball around ``z`` stay near ``z`` and
converge to a zero of ``grad g``, where ``g`` is zero by the inequality. A random start is in the ball
with positive probability, and the number of steps that it is given exceeds any bound in the end.

For all targets but a set of measure zero the Jacobian has rank 63 at every solution (Sard), and then
the certificate succeeds as well. Neither statement bounds the time.
"""

from __future__ import annotations

from dataclasses import dataclass

import mpmath
import numpy as np
import scipy.linalg

from .sixteen import checked

_PAULI = {
    "i": np.eye(2),
    "x": np.array([[0, 1], [1, 0]]),
    "y": np.array([[0, -1j], [1j, 0]]),
    "z": np.diag([1, -1]),
}


def _pauli(names) -> np.ndarray:
    return np.kron(np.kron(_PAULI[names[0]], _PAULI[names[1]]), _PAULI[names[2]]).astype(complex)


def _gates() -> list[tuple]:
    """The circuit in the order of time: ``("rz", qubit)`` and so on, and ``("cx", control, target)``."""
    gates: list[tuple] = [(name, qubit) for qubit in range(3) for name in ("rz", "ry", "rz")]
    for step in range(14):
        target = 0 if step % 2 else 2
        gates += [("cx", 1, target), ("ry", 1), ("rz", 1), ("ry", target), ("rx", target)]
    return gates


def _rotations() -> tuple[np.ndarray, np.ndarray]:
    """``P`` and ``K`` with ``W(x) = exp(-i x[64] P[64] / 2) ... exp(-i x[0] P[0] / 2) K``.

    The CNOTs are moved to the front of the circuit, which turns the axes into signed Pauli strings.
    """
    fixed, axes = np.eye(8, dtype=complex), []
    for gate in reversed(GATES):
        if gate[0] == "cx":
            z = _pauli(["z" if q == gate[1] else "i" for q in range(3)])
            x = _pauli(["x" if q == gate[2] else "i" for q in range(3)])
            fixed = fixed @ (np.eye(8) + z + x - z @ x) / 2
        else:
            axis = _pauli([gate[0][1] if q == gate[1] else "i" for q in range(3)])
            axes.append(np.round(fixed @ axis @ fixed.conj().T))
    return np.array(axes[::-1]), np.round(fixed)


GATES = _gates()
AXES, FIXED = _rotations()
_STRINGS = [a + b + c for a in "ixyz" for b in "ixyz" for c in "ixyz"][1:]
_BASIS = np.array([_pauli(names) for names in _STRINGS])  # the 63 Pauli strings but the identity
_TRACE = _BASIS.transpose(0, 2, 1).reshape(63, 64) / 8  # rows: tr(P_v M) / 8


def _evaluate(x: np.ndarray, goal: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """``g``, the residual ``r`` and the matrix ``J`` with ``grad g = 2 J^T r`` for ``goal = V K^†``.

    With ``M = W V^†``, ``r`` has the imaginary parts of the Pauli coefficients of ``M``, up to sign.
    """
    product, turned = np.eye(8, dtype=complex), np.empty((65, 8, 8), complex)
    for k in range(64, -1, -1):
        step = product @ AXES[k]
        product = np.cos(x[k] / 2) * product - 1j * np.sin(x[k] / 2) * step
        turned[k] = product @ AXES[k] @ product.conj().T
    m = product @ goal.conj().T
    value = np.linalg.norm(product - goal) ** 2 / 8
    return value, -(_TRACE @ m.reshape(64)).imag, (_TRACE @ turned.reshape(65, 64).T).real.T / 2


def _descend(
    x: np.ndarray, goal: np.ndarray, steps: int, accuracy: float, damping: float = 0.1
) -> tuple[float, np.ndarray]:
    """Damped Gauss-Newton steps from ``x``. Ends early where the gradient is tiny but ``g`` is not, at a local minimum
    for example. This cannot happen close to a solution, where ``g`` is below 1e-10."""
    value, r, jacobian = _evaluate(x, goal)
    for _ in range(steps):
        half_gradient = jacobian @ r
        if np.linalg.norm(r) < min(1e-14, accuracy / 100) or np.linalg.norm(half_gradient) < 1e-10 < value:
            break
        step = -np.linalg.solve(jacobian @ jacobian.T + damping * np.eye(65), half_gradient)
        trial = _evaluate(x + step, goal)
        if trial[0] <= value + 1e-4 * 2 * half_gradient @ step or (value < 1e-20 and trial[0] <= value):
            x, (value, r, jacobian), damping = x + step, trial, max(damping / 5, 1e-13)
        elif value < accuracy**2 or damping > 1e8:
            break
        else:
            damping *= 4
    return value, x


def _magnify(x: np.ndarray, goal: np.ndarray, accuracy: float) -> tuple[float, np.ndarray]:
    """Solve ``W(y) = W(x) exp(s H)`` for ``s`` from 0.05 down to where the right side is ``goal``."""
    base = matrix(x) @ FIXED.conj().T
    rest = scipy.linalg.logm(base.conj().T @ goal)
    last = np.linalg.norm(rest)

    def target(s):
        return base @ scipy.linalg.expm(s / last * rest)

    s = max(0.05, 2 * last)
    value, x = _descend(x, target(s), 600, accuracy)
    slope, ratio = np.zeros(65), 0.5
    while value < accuracy**2 and s > last:
        following = max(ratio * s, last)
        value, y = _descend(x + slope * (following - s), target(following), 40, accuracy, damping=1e-3 * following**2)
        if value < accuracy**2:
            slope, x, s, ratio = (y - x) / (following - s), y, following, max(0.8 * ratio, 0.1)
        elif ratio < 0.95:
            value, ratio = 0.0, ratio ** (1 / 3)
    return value, x


@dataclass
class Result:
    """``W(angles) = unitary`` with ``unitary`` the target times a phase; ``starts`` random starts were used."""

    angles: np.ndarray
    unitary: np.ndarray
    starts: int

    @property
    def error(self) -> float:
        """The largest error of an entry."""
        return float(np.abs(matrix(self.angles) - self.unitary).max())

    def circuit(self):
        """The circuit for Qiskit. The first tensor factor of the target is qubit 0."""
        from qiskit import QuantumCircuit

        circuit, angles = QuantumCircuit(3), iter(self.angles)
        for name, *qubits in GATES:
            circuit.cx(*qubits) if name == "cx" else getattr(circuit, name)(next(angles), *qubits)
        return circuit


def matrix(angles: np.ndarray) -> np.ndarray:
    """The matrix of the circuit with these angles."""
    product = np.eye(8, dtype=complex)
    for k in range(64, -1, -1):
        product = np.cos(angles[k] / 2) * product - 1j * np.sin(angles[k] / 2) * (product @ AXES[k])
    return product @ FIXED


def synthesize(target: np.ndarray, seed=None, accuracy: float = 1e-12, max_starts: int | None = None) -> Result:
    """Angles for any 8x8 unitary, up to its global phase, with ``|W - V| < sqrt(8) accuracy``. Without ``max_starts``
    it ends with probability one; with it, ``RuntimeError`` if that many random starts do not suffice."""
    if accuracy < 1e-14:
        raise ValueError("double precision does not reach this accuracy; certify14 gives angles with more digits")
    rng = np.random.default_rng(seed)
    left, _, right = np.linalg.svd(checked(target))
    unitary = left @ right
    unitary = unitary / np.linalg.det(unitary) ** (1 / 8)
    start = 0
    while max_starts is None or start < max_starts:
        start += 1
        lift = unitary * np.exp(1j * np.pi / 4 * rng.integers(8))
        goal = lift @ FIXED.conj().T
        value, x = _descend(rng.uniform(-np.pi, np.pi, 65), goal, 150 + 10 * start, accuracy)
        if accuracy**2 <= value < 1e-3:
            value, x = _magnify(x, goal, accuracy)
        if value < accuracy**2:
            if _same(x, lift):
                return Result(np.remainder(x + np.pi, 2 * np.pi) - np.pi, lift, start)
            return _exact_turns(x, lift, start)
    raise RuntimeError(f"no solution found with {max_starts} random starts")


def _same(x, lift) -> bool:
    """Whether the angles, reduced to [-π, π), still give ``lift`` and not ``-lift``."""
    return np.vdot(matrix(np.remainder(x + np.pi, 2 * np.pi) - np.pi), lift).real > 0


def _exact_turns(x, lift, start) -> Result:
    """As a turn by 2π is -1, an odd number of them needs one angle outside of (-π, π]."""
    x = np.remainder(x + np.pi, 2 * np.pi) - np.pi
    x[0] += 2 * np.pi
    return Result(x, lift, start)


# ---- certificate and more digits ----


def _mp_system(x, goal):
    """The residual, ``J`` and ``|M - 1|`` of :func:`_evaluate` with the precision of mpmath, as lists."""

    def entries(matrix, transpose):  # the one nonzero entry of each column (or row): its index and value
        out = []
        for k in range(8):
            line = matrix[:, k] if transpose else matrix[k]
            m = int(np.flatnonzero(line)[0])
            out.append((m, mpmath.mpc(complex(line[m]))))
        return out

    columns = [entries(axis, True) for axis in AXES]
    strings = [entries(p, False) for p in _BASIS]
    product, turned = [[mpmath.mpc(i == j) for j in range(8)] for i in range(8)], [None] * 65
    for k in range(64, -1, -1):
        c, s = mpmath.cos(x[k] / 2), -1j * mpmath.sin(x[k] / 2)
        product = [[c * row[j] + s * row[columns[k][j][0]] * columns[k][j][1] for j in range(8)] for row in product]
        moved = [[row[columns[k][j][0]] * columns[k][j][1] for j in range(8)] for row in product]
        turned[k] = [[mpmath.fdot(moved[i], [mpmath.conj(z) for z in product[j]]) for j in range(8)] for i in range(8)]
    m = [[mpmath.fdot(product[i], [mpmath.conj(z) for z in goal[j]]) for j in range(8)] for i in range(8)]

    def trace(a, p):
        return mpmath.fsum(p[r][1] * a[p[r][0]][r] for r in range(8)) / 8

    residual = [-trace(m, p).imag for p in strings]
    jacobian = [[trace(a, p).real / 2 for a in turned] for p in strings]
    distance = mpmath.sqrt(mpmath.fsum(abs(m[i][j] - (i == j)) ** 2 for i in range(8) for j in range(8)))
    return residual, jacobian, distance


def _mp_goal(unitary):
    """The unitary next to a matrix of floats with determinant 1, times ``K^†``, to the precision of mpmath."""
    u = mpmath.matrix([[mpmath.mpc(complex(z)) for z in row] for row in unitary])
    for _ in range(8):
        u = (u + (u**-1).H) / 2
    u = u / mpmath.root(mpmath.det(u), 8)
    k = mpmath.matrix([[mpmath.mpc(complex(z)) for z in row] for row in FIXED])
    u = u * k.H
    return [[u[i, j] for j in range(8)] for i in range(8)]


def rank(result: Result) -> int:
    """The number of singular values of the Jacobian at the solution that exceed 1e-6 times the largest."""
    jacobian = _evaluate(result.angles, result.unitary @ FIXED.conj().T)[2]
    values = np.linalg.svd(jacobian, compute_uv=False)
    return int((values > 1e-6 * values[0]).sum())


def certify(result: Result, digits: int = 40):
    """A distance within which an exact solution is proved to be, and its angles to ``digits`` digits.

    ``r(x) = 0`` with ``|M - 1| < 1/2`` means ``M = 1``: the eigenvalues of the unitary ``M`` then have
    the same imaginary part and positive real parts, so ``M`` is a scalar, and ``det M = 1``. Two of the
    angles are kept. For the other 63, ``T(x) = x - A r(x)`` with ``A`` close to ``J^-1`` is a contraction by
    1/2 on the ball of radius ``2 |A r|`` if ``|1 - A J| + |A| (3/2 |M - 1| + L 2 |A r|) <= 1/2``. Here ``L = 63/4``
    bounds the second derivative of ``r``, as each of ``M`` has norm 1/4 at most, and ``3/2 |M - 1|`` bounds the
    distance of ``J`` to the derivative of ``r``: the entries are ``Re tr(P_v P_k) / 16`` and ``Re tr(P_v P_k M) / 16``
    with ``P_k`` the turned axis of angle ``k``. If the inequality does not hold, the angles are corrected
    with many digits and it is tried again. Returns ``None`` if it never holds, as where ``J`` is singular.
    """
    proof = certificate(result, digits)
    return None if proof is None else proof[:2]


def certificate(result: Result, digits: int = 40):
    """As :func:`certify`, with a third entry, the left sides of the two inequalities, which are at most 1/2."""
    with mpmath.workdps(digits + 15):
        given = [mpmath.mpf(float(a)) for a in result.angles]
        x, goal = list(given), _mp_goal(result.unitary)

        def norm(z):
            return mpmath.sqrt(mpmath.fsum(a * a for a in z))

        for _ in range(4):
            residual, jacobian, distance = _mp_system(x, goal)
            rough = np.array([[float(z) for z in row] for row in jacobian])
            keep = np.sort(scipy.linalg.qr(rough, pivoting=True, mode="r")[1][:63])
            if np.linalg.svd(rough[:, keep], compute_uv=False)[-1] < 1e-11:
                return None
            rows = [[mpmath.mpf(float(z)) for z in row] for row in np.linalg.inv(rough[:, keep])]
            columns = [[jacobian[v][k] for v in range(63)] for k in keep]
            defect = norm(
                mpmath.fdot(row, column) - (i == j) for i, row in enumerate(rows) for j, column in enumerate(columns)
            )
            size = norm(z for row in rows for z in row)
            step = [-mpmath.fdot(row, residual) for row in rows]
            radius = 2 * norm(step)
            slope = defect + size * (1.5 * distance + mpmath.mpf(63) / 4 * radius)
            sides = float(slope), float(distance + 4 * radius)
            proved = slope <= 0.5 and distance + 4 * radius <= 0.5
            if proved:
                break
            for k, s in zip(keep, step, strict=True):
                x[k] += s
        if not proved:
            return None
        radius += norm(a - b for a, b in zip(x, given, strict=True))
        while mpmath.sqrt(mpmath.fsum(s * s for s in step)) > mpmath.mpf(10) ** (-digits):
            for k, s in zip(keep, step, strict=True):
                x[k] += s
            residual, _, _ = _mp_system(x, goal)
            step = [-mpmath.fdot(row, residual) for row in rows]
        return float(radius), [mpmath.nstr(a, digits) for a in x], sides


if __name__ == "__main__":
    gauss = np.random.default_rng(0).normal(size=(2, 8, 8))
    found = synthesize(np.linalg.qr(gauss[0] + 1j * gauss[1])[0], seed=0)
    print(found.circuit().draw(fold=150))
    proof = certify(found)
    print(f"{found.starts} random starts, largest error of an entry {found.error:.1e}")
    print("no certificate" if proof is None else f"proved: an exact solution is within {proof[0]:.1e} of these angles")
