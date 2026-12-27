"""Sixteen CNOTs for every three-qubit unitary, by linear algebra and the solution of two equations.

Section II of the manuscript in ``manuscript/``. Qubit 0 is the first tensor factor. One qubit, the pivot ``p``, is
singled out; ``b`` and ``c`` are the other two.

1. Frames. Single-qubit gates on the pivot at both ends turn ``U`` into ``U' = [[A, B], [C, D]]``. The cosine-sine
   decomposition ``U' = diag(L0, L1) M diag(R0, R1)`` gives ``V = L0 L1^†`` and ``W = R0^† R1``. Both must have a
   spectrum ``e^{iφ}{e^{±iu}, e^{±iv}}``; these are two real equations ``F = G = 0`` for the four real parameters of the
   frames. Newton's method from random frames solves them for most targets. If it fails, bisection does: on the curve
   ``det A = 0`` a phase ``z`` is free in ``V = L0 diag(1, 1, 1, z) L1^†`` and ``W = R0^† diag(1, 1, 1, 1/z) R1``, and
   ``2 z^{3/2} (F + iG)`` is a cubic polynomial in ``z``. The index ``N`` of a point of the curve is the number of roots
   inside the unit circle. Exchanging both frames with the orthogonal ones takes ``N`` to ``3 - N``, and the curve is
   connected, so the index changes somewhere on it. There a root is on the circle, which is a solution.
2. Because of their spectra, each of the two outer multiplexors takes 2 CNOTs. What is left between them is one gate
   ``diag(K0, K1)``. The two outer gates on ``b, c`` take 2 CNOTs each after a rotation ``exp(it Z⊗Z)``, whose
   inverse is passed on to ``K0`` and ``K1``.
3. ``diag(K0, K1)`` takes 8 CNOTs, in closed form (``_multiplexor``).

The total is 2 + 2 + 8 + 2 + 2 = 16. That a solution exists is a theorem for every ``U``, Toffoli and its neighbours
included. Gates that are block diagonal in some frame of one qubit (Toffoli, CCZ, Fredkin, any gate controlled by one
qubit) need step 3 only and take at most 8. Every circuit is checked against the target before it is returned.

The reduction to the two conditions is due to Yu and Qian (OpenRSI Physics Commons, issue 3670); the
first program with 8 CNOTs for ``diag(K0, K1)`` is Tahir's.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import Operator
from qiskit.synthesis import OneQubitEulerDecomposer, TwoQubitBasisDecomposer, TwoQubitWeylDecomposition

I2, I4 = np.eye(2), np.eye(4)
PAULIS = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
CX, CZ = CXGate().to_matrix(), np.diag([1.0, 1, 1, -1])
YY = np.kron(PAULIS[1], PAULIS[1])
ZZ_PHASES = np.array([1, -1, -1, 1])
SIGNS = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, -1, 1], [1, -1, 1, -1]])  # 1, (-1)^b, (-1)^(b+c), (-1)^c
QUATERNIONS = [I2 + 0j, *(1j * PAULIS)]
# The antisymmetric 4x4 matrices: U Σ(v) U^T = Σ(O v) with O in SO(6). The first three entries of v belong to b.
_EPS = np.array([[0, 1], [-1, 0]])
SIX = np.array([np.kron(s @ _EPS, _EPS) for s in PAULIS] + [1j * np.kron(_EPS, s @ _EPS) for s in PAULIS])
PIVOTS = [[p] + [q for q in range(3) if q != p] for p in range(3)]
_EULER = OneQubitEulerDecomposer("U")
_CNOTS = TwoQubitBasisDecomposer(CXGate())
_WITH = (_CNOTS.decomp0, _CNOTS.decomp1, _CNOTS.decomp2_supercontrolled, _CNOTS.decomp3_supercontrolled)


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def _zz(t: float) -> np.ndarray:
    return np.diag(np.exp(1j * t * ZZ_PHASES))


def _special(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.linalg.det(matrix) ** (1 / len(matrix))


def _polar(matrix: np.ndarray) -> np.ndarray:
    left, _, right = np.linalg.svd(matrix)
    return left @ right


# --- Spectra --------------------------------------------------------------------------------------------------------


def _eig(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues and orthonormal eigenvectors of a normal matrix."""
    schur, vectors = scipy.linalg.schur(matrix, output="complex")
    return np.diag(schur).copy(), vectors


def _pairing(values: np.ndarray):
    """``(gap, ((i, j), (k, m)))``: of the two pairings of neighbours on the circle, the one closer to
    ``λi λj = λk λm``. Only these two can meet it."""
    t = np.angle(values)
    a, b, c, d = np.argsort(t)
    pairings = ((a, b), (c, d)), ((b, c), (d, a))
    return min((abs(_wrap(t[i] + t[j] - t[k] - t[m])), ((i, j), (k, m))) for (i, j), (k, m) in pairings)


def _test(matrix: np.ndarray, root: complex) -> float:
    """``Im (tr T)² / root`` with ``root² = det T``; zero if and only if the spectrum is paired. As the product of the
    sines of the three gaps it stays accurate where two or three of them are small, unlike the trace."""
    t = np.angle(np.linalg.eigvals(matrix))
    mean = t.mean()
    t = t - mean
    sign = np.sign((np.exp(2j * mean) * np.conj(root)).real)
    return 4 * sign * np.sin(t[0] + t[1]) * np.sin(t[0] + t[2]) * np.sin(t[1] + t[2])


def _paired_root(matrix: np.ndarray):
    """``E``, ``Δ``, ``(p, q, r)`` with ``E Δ² E^† = T`` and ``Δ_bc = exp i(p + (-1)^b q + (-1)^(b+c) r)``."""
    values, vectors = _eig(matrix)
    (i, j), (k, m) = _pairing(values)[1]
    t = np.angle(values)
    center = (t[i] + t[j]) / 2
    u, w = _wrap(t[i] - center), _wrap(t[k] - center)
    p, q, r = center / 2, (u + w) / 4, (u - w) / 4
    delta = np.exp(1j * np.array([p + q + r, p + q - r, p - q - r, p - q + r]))  # bc = 00, 01, 10, 11
    return vectors[:, [i, k, j, m]], delta, (p, q, r)


# --- Two-qubit gates ------------------------------------------------------------------------------------------------


def _twist(gate: np.ndarray, root: complex) -> tuple[float, float]:
    """``Im tr(T J T^t J) / 4`` for ``T = gate / √root``, ``root² = det`` and ``J = Y⊗Y``. It is zero if and only if the
    gate takes two CNOTs (Shende, Bullock and Markov). As ``sin 2α sin 2β sin 2γ`` of the canonical parameters it stays
    accurate where two of them are small. The second value is ``|γ|``, the least of them."""
    weyl = TwoQubitWeylDecomposition(gate, fidelity=None)
    sign = np.sign((np.exp(2j * weyl.global_phase) * np.conj(root)).real)
    return sign * np.prod(np.sin(2 * np.array([weyl.a, weyl.b, weyl.c]))), abs(weyl.c)


def _zz_angle(gate: np.ndarray, h: float = 0.1) -> float:
    """``t`` such that ``exp(it Z⊗Z) gate`` takes two CNOTs (Shende, Bullock and Markov, Proposition III.3)."""
    normal, root = _special(gate), np.sqrt(np.linalg.det(gate) + 0j)
    product = normal @ YY @ normal.T @ YY
    sine, cosine = -np.trace(product).imag, np.trace(ZZ_PHASES[:, None] * product).real
    t = 0.5 * np.arctan2(sine, cosine) if np.hypot(sine, cosine) > 1e-13 else 0.0  # else every t will do, or nearly
    for _ in range(3):  # the twist is a multiple of sin 2(t - t0); two values give t0
        (now, least), (then, _) = _twist(_zz(t) @ gate, root), _twist(_zz(t + h) @ gate, root)
        cosine = (then - now * np.cos(2 * h)) / np.sin(2 * h)
        if least < 1e-15 or cosine == 0:
            break
        t -= 0.5 * np.arctan(now / cosine)
    return t


def _single(circuit: QuantumCircuit, matrix: np.ndarray, qubit: int) -> None:
    """A single-qubit unitary, as a ``UGate``."""
    theta, phi, lam, phase = _EULER.angles_and_phase(matrix)
    circuit.u(theta, phi, lam, qubit)
    circuit.global_phase += phase


def _pair(circuit: QuantumCircuit, matrix: np.ndarray, most: int) -> None:
    """A two-qubit unitary on ``b, c`` with the fewest CNOTs, at most ``most``. Calling Qiskit's decomposer itself would
    round the canonical parameters: it accepts a gate infidelity of 1e-9."""
    weyl = TwoQubitWeylDecomposition(matrix, fidelity=None)
    for decompose in _WITH[: most + 1]:
        gates = [np.asarray(gate) for gate in decompose(weyl)]  # on c, b, then again after each CNOT
        layers = [np.kron(b, c) for c, b in zip(gates[::2], gates[1::2], strict=True)]
        product = layers[0]
        for layer in layers[1:]:
            product = layer @ CX @ product
        overlap = np.vdot(product, matrix)
        if abs(overlap) > 1 and np.abs(product * overlap / abs(overlap) - matrix).max() < 5e-14:
            break
    for k in range(0, len(gates), 2):
        if k:
            circuit.cx(2, 1)
        _single(circuit, gates[k], 2), _single(circuit, gates[k + 1], 1)


def _z(circuit: QuantumCircuit, t: float) -> None:
    circuit.rz(-2 * t, 0)  # exp(it Z) on the pivot


# --- Block-diagonal gates -------------------------------------------------------------------------------------------


def _dot(v: np.ndarray) -> np.ndarray:
    return np.tensordot(v, PAULIS, 1)


def _to_z(n: np.ndarray) -> np.ndarray:
    """``g`` with ``g (n·σ) g^† = Z``."""
    return np.linalg.eigh(-_dot(n))[1].conj().T


def _to_xy(e: np.ndarray, f: np.ndarray) -> np.ndarray:
    """``g`` with ``g (e·σ) g^† = X`` and ``g (f·σ) g^† = Y``."""
    q = np.linalg.eigh(-_dot(np.cross(e, f)))[1]
    q[:, 1] *= np.conj(np.vdot(q[:, 0], _dot(e) @ q[:, 1]))
    return q.conj().T


def _planes(rotation: np.ndarray) -> list[np.ndarray]:
    """Three orthogonal planes that a rotation of R^6 maps to themselves, the one it turns least first."""
    schur, vectors = scipy.linalg.schur(rotation, output="real")
    planes, single, k = [], [], 0
    while k < 6:
        if k < 5 and schur[k + 1, k] != 0:
            planes.append((abs(np.arctan2(schur[k + 1, k], schur[k, k])), vectors[:, k : k + 2]))
            k += 2
        else:
            single.append((schur[k, k] < 0, k))
            k += 1
    single.sort()
    planes += [(np.pi * s, vectors[:, [i, j]]) for (s, i), (_, j) in zip(single[::2], single[1::2], strict=True)]
    return [plane for _, plane in sorted(planes, key=lambda item: item[0])]


def _imaginary_trace(gate: np.ndarray) -> float:
    """``Im tr X / 4`` for ``det X = 1``, as a product of sines of three eigenphases."""
    t = np.angle(np.linalg.eigvals(gate))
    return np.sin((t[0] + t[1]) / 2) * np.sin((t[0] + t[2]) / 2) * np.sin((t[1] + t[2]) / 2)


def _common_zero(functions, size: int) -> np.ndarray:
    """A unit vector at which homogeneous linear functions vanish. They are evaluated on a basis that contains the
    vector found before, twice more than exact arithmetic would need, because they are accurate where they are small."""
    basis = np.eye(size)
    for k in range(3):
        rows = np.array([functions(v) for v in basis.T]).T
        norms = np.linalg.norm(rows, axis=1)
        rows = rows[norms > 0] / norms[norms > 0, None]
        kernel = np.linalg.svd(rows)[2][len(rows) :] if len(rows) else np.eye(size)
        v = kernel.T @ kernel[:, 0] if k and np.linalg.norm(kernel[:, 0]) > 0.1 else kernel[-1]
        v = basis @ v / np.linalg.norm(v)
        basis = np.linalg.qr(np.column_stack([v, basis]))[0]
    return v


def _multiplexor(k0: np.ndarray, k1: np.ndarray) -> tuple[list[np.ndarray], float]:
    """``G0``, ..., ``G3`` and ``φ`` with ``K0 = G3 G2 G1 G0`` and ``K1 = e^{iφ} G3 P G2 P G1 P G0``, ``P = Z⊗I``. Here
    ``G0`` is local, ``G1`` takes one CNOT, ``G2`` and ``G3`` take two; with the three controlled ``P`` that is eight.

    ``K0^† K1 = e^{iφ} R3 R2 R1`` is written as a product of three conjugates of ``P``. In SO(6) such a conjugate keeps
    the vectors of a plane ``S`` and reverses those orthogonal to it. It is ``g^† P g`` with a local ``g`` if ``S`` lies
    in the space R^3 of ``b``, and with a ``g`` of one CNOT if ``S`` meets this space."""
    phase = np.linalg.det(k0.conj().T @ k1) ** 0.25
    relative = k0.conj().T @ k1 / phase
    # R1 = n·σ on b such that X = K0^† K1 R1 has a real trace: X keeps a plane and turns two others
    n = _common_zero(lambda v: [_imaginary_trace(relative @ np.kron(_dot(v), I2))], 3)
    x = relative @ np.kron(_dot(n), I2)
    kept, *turned = _planes(np.einsum("jab,ac,kcd,bd->jk", SIX.conj(), x, SIX, x, optimize=True).real / 4)
    # e is on b and orthogonal to the plane kept; S2 is spanned by its projections on the two others
    e = np.append(np.linalg.svd(kept[:3].T)[2][2], np.zeros(3))
    first, second = (
        shadow / np.linalg.norm(shadow) if np.linalg.norm(shadow) > 1e-13 else plane[:, 0]
        for plane, shadow in ((plane, plane @ (plane.T @ e)) for plane in turned)
    )
    a = (first @ e) * second - (second @ e) * first  # S2 is also spanned by e and a
    r2 = 1j * np.tensordot(e, SIX, 1) @ np.tensordot(a, SIX, 1).conj().T
    r3 = x @ r2
    # M1^† P M1 = R2, where M1 is made of local gates and one CZ
    f = a[:3] if np.linalg.norm(a[:3]) > 1e-13 else np.linalg.svd(e[None, :3])[2][1]
    f = f - (f @ e[:3]) * e[:3]
    f /= np.linalg.norm(f)
    cosine, sine = a[:3] @ f, np.linalg.norm(a[3:])
    on_c = _to_z(a[3:] / sine) if sine > 1e-14 else I2
    m1 = np.kron(_to_z(np.array([sine, 0, -cosine])), I2) @ CZ @ np.kron(_to_xy(e[:3], f), on_c)
    # M3^† P M3 = R3; the gate diag(w, I) commutes with P, and the conditions on G2 and G3 are linear in w
    m3 = _special(np.linalg.eigh(-(r3 + r3.conj().T) / 2)[1].conj().T)
    second, third = _special(m3 @ m1.conj().T), _special(k0 @ m3.conj().T)

    def commuting(v):
        return scipy.linalg.block_diag(np.tensordot(v, QUATERNIONS, 1), I2)

    def twists(v):
        return [_twist(commuting(v) @ second, 1)[0], _twist(third @ commuting(v).conj().T, 1)[0]]

    w = commuting(_common_zero(twists, 4))
    g0 = np.kron(_to_z(n), I2)
    gates = [g0, m1 @ g0.conj().T, w @ m3 @ m1.conj().T, k0 @ m3.conj().T @ w.conj().T]
    return gates, np.angle(phase)


def _block_diagonal(circuit: QuantumCircuit, k0: np.ndarray, k1: np.ndarray) -> None:
    """``diag(K0, K1)`` with at most 8 CNOTs."""
    gates, phase = _multiplexor(k0, k1)
    for k, (gate, most) in enumerate(zip(gates, (0, 1, 2, 2), strict=True)):
        if k:
            circuit.h(1), circuit.cx(0, 1), circuit.h(1)
        _pair(circuit, gate, most)
    circuit.rz(phase, 0)  # the phase between K0 and K1
    circuit.global_phase += phase / 2


def _demultiplexed(circuit: QuantumCircuit, k0: np.ndarray, k1: np.ndarray) -> None:
    """Another way, by ``K0 K1^† = E Δ² E^†``: up to 9 CNOTs, but fewer than 8 for some gates, among them Toffoli."""
    values, vectors = _eig(k0 @ k1.conj().T)
    delta = np.sqrt(values)
    inner = delta[:, None] * (vectors.conj().T @ k1)  # diag(K0, K1) = (I ⊗ E) diag(Δ, Δ^†) (I ⊗ inner)
    t = _zz_angle(inner)
    a, d, e, g = SIGNS @ np.angle(delta) / 4
    _pair(circuit, _zz(t) @ inner, 2)
    if max(abs(d), abs(e), abs(g)) > 1e-14:
        circuit.cx(2, 0), _z(circuit, g), circuit.cx(1, 0), _z(circuit, e), circuit.cx(2, 0), _z(circuit, d)
        circuit.cx(1, 0)
    _z(circuit, a)
    _pair(circuit, vectors @ _zz(-t), 3)


# --- Frames ---------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class _Point:
    """Frames with the cosine-sine decomposition there; on the curve ``det A = 0`` the last cosine is zero.
    ``root_v² = det V`` and ``root_w² = det W``, with signs linked such that ``F + iG`` is defined up to one sign."""

    fx: np.ndarray  # columns x and x^⊥
    fy: np.ndarray  # rows y and y^⊥
    l0: np.ndarray
    l1: np.ndarray
    r0: np.ndarray
    r1: np.ndarray
    cos: np.ndarray
    sin: np.ndarray
    root_v: complex
    root_w: complex

    @property
    def v(self):
        return self.l0 @ self.l1.conj().T

    @property
    def w(self):
        return self.r0.conj().T @ self.r1

    def turned(self, z: complex) -> _Point:
        """The same point of the curve with another choice of the free phase."""
        l0, r1 = self.l0.copy(), self.r1.copy()
        l0[:, 3] *= z
        r1[3] *= np.conj(z)
        s = np.sqrt(z)
        return dataclasses.replace(self, l0=l0, r1=r1, root_v=self.root_v * s, root_w=self.root_w / s)

    def rotated(self, low, high, turn_low: np.ndarray, turn_high: np.ndarray, half_low, half_high) -> _Point:
        """Singular vectors with the numbers ``low`` turned as at a cosine zero, those with the numbers ``high`` as at a
        sine zero, by unitary matrices with determinants ``half²``. The product changes in proportion to these cosines
        and sines."""
        l0, r0, r1 = self.l0.copy(), self.r0.copy(), self.r1.copy()
        l0[:, low], r1[low] = l0[:, low] @ turn_low, turn_low.conj().T @ r1[low]
        l0[:, high], r0[high] = l0[:, high] @ turn_high, turn_high.conj().T @ r0[high]
        root_v, root_w = self.root_v * half_low * half_high, self.root_w * half_high / half_low
        return dataclasses.replace(self, l0=l0, r0=r0, r1=r1, root_v=root_v, root_w=root_w)

    def tests(self) -> np.ndarray:
        return np.array([_test(self.v, self.root_v), _test(self.w, self.root_w)])

    def gaps(self) -> list[float]:
        return [_pairing(np.linalg.eigvals(t))[0] for t in (self.v, self.w)]

    def gap(self) -> float:
        return max(self.gaps())


def _orthogonal(v: np.ndarray) -> np.ndarray:
    return np.array([-np.conj(v[1]), np.conj(v[0])])


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _random(rng: np.random.Generator) -> np.ndarray:
    return _unit(rng.normal(size=2) + 1j * rng.normal(size=2))


def _point(unitary: np.ndarray, x: np.ndarray, y: np.ndarray, root: complex, like: _Point | None = None) -> _Point:
    """The decomposition for given frames; ``root² = det U``. The sign of the roots is chosen as in ``like``."""
    fx, fy = np.array([x, _orthogonal(x)]).T, np.array([y, _orthogonal(y)])
    left, cs, right = scipy.linalg.cossin(np.kron(fy, I4) @ unitary @ np.kron(fx, I4), p=4, q=4)
    l0, l1, r0, r1 = left[:4, :4], -1j * left[4:, 4:], right[:4, :4], 1j * right[4:, 4:]
    first = np.linalg.det(r0)
    root_w = np.sqrt(np.conj(first) * np.linalg.det(r1))
    if like is not None and (root_w * np.conj(like.root_w)).real < 0:
        root_w = -root_w
    cos, sin = np.diag(cs[:4, :4]).copy(), np.diag(cs[4:, :4]).copy()
    return _Point(fx, fy, l0, l1, r0, r1, cos, sin, np.linalg.det(l0) * first * root_w / root, root_w)


def _points(unitary: np.ndarray, y: np.ndarray, root: complex) -> list[_Point]:
    """The four points of the curve ``det A = 0`` above ``y``."""
    half = np.kron(y, I4) @ unitary
    points = []
    for alpha, beta in scipy.linalg.eigvals(half[:, :4], half[:, 4:], homogeneous_eigvals=True).T:
        x = np.array([beta, -alpha])
        # if the pencil is singular, A is singular for every x
        points.append(_point(unitary, _unit(x) if np.linalg.norm(x) > 1e-14 else np.array([0.6, 0.8j]), y, root))
    return points


def _traces(point: _Point):
    """``(a, b, c, d)`` with ``(tr V)² / root_v = (a + bz)² / √z`` and ``(tr W)² / root_w = (c + d/z)² √z``."""
    v = np.sum(point.l1.conj() * point.l0, axis=0) / np.sqrt(point.root_v)
    w = np.sum(point.r0.conj() * point.r1, axis=1) / np.sqrt(point.root_w)
    return v[:3].sum(), v[3], w[:3].sum(), w[3]


def _zeros(point: _Point) -> list[list[tuple[complex, float]]]:
    """For ``F`` and for ``G`` the zeros ``z`` on the unit circle, with the slope there (the roots of two cubics)."""
    a, b, c, d = _traces(point)
    out = []
    for p, q, sign in ((a, b, 1), (c, d, -1)):  # Im (p + q s)² / √s, with s = z for F and s = 1/z for G
        square, cross, last = p * p, 2 * p * q, q * q
        s = np.roots([last, cross - np.conj(square), square - np.conj(cross), -np.conj(last)])
        s = s[np.abs(np.abs(s) - 1) < 1e-5]
        s /= np.abs(s)
        slopes = np.real((p + q * s) * (2 * q * s - (p + q * s) / 2) / np.sqrt(s))
        out.append([(value**sign, sign * slope) for value, slope in zip(s, slopes, strict=True)])
    return out


def _cubic(point: _Point) -> np.ndarray:
    """The coefficients of ``2 z^{3/2} (F + iG)``, a cubic polynomial in ``z``, from the third power down."""
    a, b, c, d = _traces(point)
    f = np.array([b * b, 2 * a * b, a * a, 0]) - np.conj([0, a * a, 2 * a * b, b * b])
    g = np.array([0, c * c, 2 * c * d, d * d]) - np.conj([d * d, 2 * c * d, c * c, 0])
    return -1j * f + g


def _index(point: _Point) -> int:
    """How many of the three roots of the cubic lie inside the unit circle. A root on the circle is a solution."""
    radii = np.abs(np.roots(_cubic(point)))
    index = int(np.sum(radii < 1))
    if len(radii) == 3 and np.abs(radii - 1).min() > 1e-4:
        return index
    # F and G nearly vanish together. On the circle F + iG makes 2 * index - 3 half turns around the origin; count them
    # by the signs of one of F and G at the zeros of the other, the one with the steeper zeros.
    zeros = _zeros(point)
    for k in sorted((0, 1), key=lambda k: -min((abs(slope) for _, slope in zeros[k]), default=0)):
        others = [(slope, point.turned(z).tests()[1 - k]) for z, slope in zeros[k]]
        turns = sum(int(np.sign(slope) * np.sign(value)) for slope, value in others) * (-1 if k == 0 else 1)
        if turns % 2:
            return (turns + 3) // 2
    return index


def _slope(point: _Point) -> complex:
    """``a / b`` for a step ``x + a x^⊥``, ``y + b y^⊥`` along the curve."""
    return -np.vdot(point.l0[:, 3], point.l1[:, 3]) / np.vdot(point.r0[3], point.r1[3])


def _nearest(points: list[_Point], pair: list[_Point], b: complex) -> tuple[list[_Point], bool]:
    """Where the points of ``pair`` are after the step ``b``, among ``points``, and whether this is beyond doubt. The
    coordinate ``a`` is linear in ``b`` where the curve is that of a gate ``u ⊗ v``, so the four points can be close."""
    found, sure = [], True
    for point in pair:
        a = np.array([np.vdot(point.fx[:, 1], p.fx[:, 0]) / np.vdot(point.fx[:, 0], p.fx[:, 0]) for p in points])
        k = int(np.argmin(np.abs(a - b * _slope(point))))
        sure &= bool(abs(a[k] - b * _slope(point)) < 0.1 * np.abs(np.delete(a, k) - a[k]).min())
        found.append(points[k])
    return found, sure and found[0] is not found[1]


def _merging(unitary: np.ndarray, root: complex, points: list[_Point], basis: np.ndarray):
    """Two points above ``y`` with different indices are followed on the path on which the difference of their
    coordinates ``x_2 / x_1`` in ``basis`` shrinks to zero in a straight line. There they merge and have the same index,
    so one of them jumps on the way. Returns the step where this happens as a function of ``t`` in [0, 1]."""

    def difference(pair):
        """The difference of the coordinates and its derivative with respect to ``b``."""
        x = [basis.conj().T @ point.fx[:, 0] for point in pair]
        slopes = [_slope(point) * np.conj(np.linalg.det(basis)) / v[0] ** 2 for point, v in zip(pair, x, strict=True)]
        return np.linalg.det(np.array(x)[::-1]) / (x[0][0] * x[1][0]), slopes[0] - slopes[1]

    different = [pair for pair in itertools.combinations(points, 2) if _index(pair[0]) != _index(pair[1])]
    pair = min(different, key=lambda pair: abs(difference(pair)[0]))
    start, part = [_index(point) for point in pair], 0.3
    for _ in range(300):
        d, slope = difference(pair)
        if d == 0 or slope == 0 or not np.isfinite(slope):
            return None
        b = -part * d / (2 * slope)  # takes the square of d, which is smooth where the points merge, to (1 - part) d²

        def at(t, pair=pair, b=b):
            y, across = pair[0].fy
            return _nearest(_points(unitary, _unit(y + t * b * across), root), pair, t * b)

        moved, sure = at(1)
        if not sure or abs(difference(moved)[0] ** 2 - (1 - part) * d**2) > 0.5 * part * abs(d) ** 2:
            part /= 2
            if part < 1e-6:
                return None
        elif [_index(point) for point in moved] != start:
            if part < 0.02:
                return lambda t: at(t)[0]
            part /= 4  # within a long step the points might be mistaken for each other
        else:
            pair, part = moved, min(1.5 * part, 0.7)
    return None


def _between(one: _Point, other: _Point, small: float = 1e-11, steps: int = 45) -> _Point:
    """Two decompositions for nearly the same frames, but with different indices. This happens where the path meets a
    point at which ``B`` is singular too. There more is free than ``z``: a unitary matrix that turns the singular
    vectors with a small sine. On the way from the identity to the matrix that gives the other decomposition the index
    jumps."""
    sets = [np.flatnonzero(values < small) for values in (one.cos, one.sin)]
    logarithms = []
    for k in sets:
        turn = one.l0[:, k].conj().T @ other.v @ one.l1[:, k] if len(k) else np.eye(0)
        values, vectors = _eig(_polar(turn)) if len(k) else (np.ones(0), np.eye(0))
        logarithms.append((np.angle(values), vectors))

    def at(t):
        turns = [vectors * np.exp(1j * t * angles) @ vectors.conj().T for angles, vectors in logarithms]
        return one.rotated(*sets, *turns, *(np.exp(0.5j * t * angles.sum()) for angles, _ in logarithms))

    low, high, start = 0.0, 1.0, _index(one)
    for _ in range(steps):
        middle = (low + high) / 2
        low, high = (middle, high) if _index(at(middle)) == start else (low, middle)
    found = [point.turned(z) for t in (low, high) for point in [at(t)] for zeros in _zeros(point) for z, _ in zeros]
    return min([one, *found], key=_Point.gap)


def _bisection(unitary: np.ndarray, y: np.ndarray, basis: np.ndarray, steps: int = 52) -> _Point | None:
    """A point of the curve with ``F = G = 0``, where an index jumps. If the indices of the four points above ``y`` are
    all ``N``, they jump on the way from ``y`` to ``y^⊥``, where they are ``3 - N``. If not, two points with different
    indices are followed until they merge. ``None`` only if rounding errors make this impossible."""
    root = np.sqrt(np.linalg.det(unitary) + 0j)
    points = _points(unitary, y, root)
    if len({_index(point) for point in points}) > 1:
        at = _merging(unitary, root, points, basis)
        if at is None:
            return None
    else:

        def at(t):
            return _points(unitary, np.cos(np.pi / 2 * t) * y + np.sin(np.pi / 2 * t) * _orthogonal(y), root)

    start, low, high = [_index(point) for point in at(0.0)], 0.0, 1.0
    for _ in range(steps):
        middle = (low + high) / 2
        if [_index(point) for point in at(middle)] == start:
            low = middle
        else:
            high = middle
    before, after = at(low), at(high)
    found = [point.turned(z) for point in before + after for zeros in _zeros(point) for z, _ in zeros]
    best = min(found, key=_Point.gap, default=None)
    if best is None or best.gap() > 1e-6:
        for one in before:
            other = min(after, key=lambda point: abs(np.linalg.det(np.array([one.fx[:, 0], point.fx[:, 0]]))))
            if _index(other) != _index(one):
                best = min(filter(None, (best, _between(one, other))), key=_Point.gap)
    return best


def _newton(unitary: np.ndarray, x: np.ndarray, y: np.ndarray, steps: int = 40) -> _Point:
    """Gauss-Newton for ``F = G = 0`` in the four real parameters of ``x`` and ``y``. Next to a point where ``A`` or
    ``B`` is singular everything changes on the scale of the distance to it, which bounds the steps."""
    root = np.sqrt(np.linalg.det(unitary) + 0j)

    def moved(step, like):
        frames = (_unit(v + (a + 1j * b) * _orthogonal(v)) for v, a, b in ((x, *step[:2]), (y, *step[2:])))
        return _point(unitary, *frames, root, like)

    now = _point(unitary, x, y, root)
    for _ in range(steps):
        scale = max(min(now.cos.min(), now.sin.min()), 1e-15)
        gaps = np.array(now.gaps())
        if gaps.max() < max(3e-15, 1e-16 / scale):
            break
        h = 1e-4 * scale
        jacobian = np.array([moved(e, now).tests() - moved(-e, now).tests() for e in h * np.eye(4)]).T / (2 * h)
        value, norms, open_ = now.tests(), np.maximum(np.linalg.norm(jacobian, axis=1), 1e-300), gaps > 1e-15
        step = -np.linalg.lstsq((jacobian / norms[:, None])[open_], (value / norms)[open_], rcond=1e-9)[0]
        step *= min(1, 0.5 * scale / max(np.linalg.norm(step), 1e-300))
        for part in (1, 0.5, 0.25, 0.1, 0.03):
            trial = moved(part * step, now)
            if np.linalg.norm(trial.tests() / norms) < (1 - 1e-3 * part) * np.linalg.norm(value / norms):
                now, x, y = trial, trial.fx[:, 0], trial.fy[0]
                break
        else:
            break
    return now


def _hermitian(n: int) -> list[np.ndarray]:
    basis = []
    for i, j in itertools.combinations_with_replacement(range(n), 2):
        for value in (1, 1j) if i < j else (1,):
            matrix = np.zeros((n, n), dtype=complex)
            matrix[i, j], matrix[j, i] = value, np.conj(value)
            basis.append(matrix)
    return basis


def _polish(point: _Point, small: float = 1e-4, steps: int = 12, h: float = 1e-6) -> _Point:
    """Newton's method for ``F = G = 0`` in what the cosine-sine decomposition leaves nearly free. Singular vectors with
    cosines below ``small`` may be turned into each other, and so may those with sines below ``small``. This changes
    ``U'`` in proportion to these cosines and sines, so of all solutions the one is taken that changes it least. It
    matters next to gates such as Toffoli, where rounding errors of ``y`` appear much larger in the singular vectors."""
    low, high = np.flatnonzero(point.cos < small), np.flatnonzero(point.sin < small)
    if point.gap() < 3e-15 or not len(low) + len(high):
        return point
    bases = [np.array(_hermitian(len(k))).reshape(len(k) ** 2, len(k), len(k)) for k in (low, high)]
    cost = np.array([
        max(values[k[a]], values[k[b]]) + 1e-15
        for k, values in ((low, point.cos), (high, point.sin))
        for a, b in itertools.combinations_with_replacement(range(len(k)), 2)
        for _ in range(2 if a < b else 1)
    ])  # fmt: skip

    def moved(step):
        generators = [np.tensordot(part, basis, 1) for part, basis in zip(np.split(step, [len(bases[0])]), bases)]
        turns = [scipy.linalg.expm(1j * g) if len(g) else np.eye(0) for g in generators]
        return point.rotated(low, high, *turns, *(np.exp(0.5j * np.trace(g).real) for g in generators))

    at, best, now = np.zeros(len(cost)), point, point
    for _ in range(steps):
        jacobian = np.array([moved(at + e).tests() - moved(at - e).tests() for e in h * np.eye(len(at))]).T / (2 * h)
        jacobian /= cost
        scale = np.maximum(np.linalg.norm(jacobian, axis=1), 1e-300)
        step = -np.linalg.lstsq(jacobian / scale[:, None], now.tests() / scale, rcond=1e-10)[0] / cost
        at = at + step * min(1, 0.3 / max(np.linalg.norm(step), 1e-300))
        now = moved(at)
        best = min(best, now, key=_Point.gap)
        if best.gap() < 3e-15:
            break
    return best


# --- Circuits -------------------------------------------------------------------------------------------------------


def _circuit(point: _Point) -> QuantumCircuit:
    """Sixteen CNOTs, for frames that pass both tests."""
    e_left, d_left, (p2, q2, r2) = _paired_root(point.v)
    e_right, d_right, (p, q, r) = _paired_root(point.w)
    f_left = d_left[:, None] * (e_left.conj().T @ point.l1)
    f_right = d_right[:, None] * (e_right.conj().T @ point.r1.conj().T)
    first, last = _zz_angle(e_right.conj().T), _zz_angle(e_left.conj().T)
    k0 = f_left @ np.diag(point.cos + 1j * point.sin) @ f_right.conj().T
    k1 = ZZ_PHASES[:, None] * (f_left @ np.diag(point.cos - 1j * point.sin) @ f_right.conj().T) * ZZ_PHASES
    circuit = QuantumCircuit(3)
    _single(circuit, point.fx.conj().T, 0)
    _pair(circuit, _zz(first) @ e_right.conj().T, 2)
    _z(circuit, -p), circuit.cx(1, 0), _z(circuit, -q), circuit.cx(2, 0), _z(circuit, -r)
    circuit.h(0)
    _block_diagonal(circuit, _zz(last) @ k0 @ _zz(-first), _zz(last) @ k1 @ _zz(-first))
    circuit.h(0)
    _z(circuit, r2), circuit.cx(2, 0), _z(circuit, q2), circuit.cx(1, 0), _z(circuit, p2)
    _pair(circuit, e_left @ _zz(-last), 2)
    _single(circuit, point.fy.conj().T, 0)
    return circuit


def _controlled(unitary: np.ndarray) -> list[QuantumCircuit]:
    """At most 8 CNOTs if ``U = (u ⊗ I) diag(K0, K1) (v^† ⊗ I)``, that is if its operator Schmidt rank is at most 2;
    at most 3 if the rank is 1, as ``U`` is then a gate on the pivot and a gate on the other two."""
    left, values, _ = np.linalg.svd(unitary.reshape(2, 4, 2, 4).transpose(0, 2, 1, 3).reshape(4, 16))
    if values[2] > 1e-12 * values[0]:
        return []
    first, second = left[:, 0].reshape(2, 2), left[:, 1].reshape(2, 2)
    circuit = QuantumCircuit(3)
    if values[1] <= 1e-12 * values[0]:
        gate = _polar(first)
        _single(circuit, gate, 0)
        _pair(circuit, (np.kron(gate.conj().T, I4) @ unitary)[:4, :4], 3)
        return [circuit]
    # the two matrices of rank one in the span, from det(first + z second) = 0
    adjugate = np.array([[first[1, 1], -first[0, 1]], [-first[1, 0], first[0, 0]]])
    poly = [np.linalg.det(second), np.trace(adjugate @ second), np.linalg.det(first)]
    tops = (
        [first + z * second for z in np.roots(poly)]
        if abs(poly[0]) > 1e-14
        else [second, first - poly[2] / poly[1] * second]
    )
    svds = [np.linalg.svd(m) for m in tops]
    u = _polar(np.array([s[0][:, 0] for s in svds]).T)
    v = _polar(np.array([s[2][0].conj() for s in svds]).T)
    turned = np.kron(u.conj().T, I4) @ unitary @ np.kron(v, I4)
    if max(np.abs(turned[:4, 4:]).max(), np.abs(turned[4:, :4]).max()) > 1e-10:
        return []
    circuits = []
    for build in (_block_diagonal, _demultiplexed):
        circuit = QuantumCircuit(3)
        _single(circuit, v.conj().T, 0)
        build(circuit, turned[:4, :4], turned[4:, 4:])
        _single(circuit, u, 0)
        circuits.append(circuit)
    return circuits


def _permute(unitary: np.ndarray, order: list[int]) -> np.ndarray:
    """The matrix with qubit ``order[k]`` as tensor factor ``k``."""
    return unitary.reshape([2] * 6).transpose(order + [3 + q for q in order]).reshape(8, 8)


def circuit_matrix(circuit: QuantumCircuit) -> np.ndarray:
    """The matrix of a circuit, with qubit 0 as the first tensor factor."""
    return Operator(circuit).reverse_qargs().data


def distance(circuit: QuantumCircuit, unitary: np.ndarray) -> float:
    """The largest error of an entry of the circuit's matrix, after the best global phase."""
    matrix = circuit_matrix(circuit)
    overlap = np.vdot(matrix, unitary)
    return np.abs(overlap / abs(overlap) * matrix - unitary).max() if abs(overlap) > 1e-9 else np.inf


def _candidates(unitary: np.ndarray, rng: np.random.Generator):
    """Frames that should meet both conditions, for one draw: Newton's method from random frames, which is the fastest
    and enough for most targets, and the bisection, which succeeds in exact arithmetic for almost every target."""

    def newton():
        return _newton(unitary, _random(rng), _random(rng))

    def bisection():
        x = _random(rng)
        return _bisection(unitary, _random(rng), np.array([x, _orthogonal(x)]).T)

    for route, search in (("Newton", newton), ("bisection", bisection)):
        try:
            point = search()
        except np.linalg.LinAlgError:  # LAPACK's cosine-sine decomposition does not always converge
            continue
        if point is not None:
            yield route, point


def synthesize(unitary, seed=None, draws: int = 60) -> QuantumCircuit:
    """A circuit of at most 16 CNOTs and of single-qubit gates whose matrix is ``unitary`` up to a phase; qubit 0 is
    the first tensor factor. Its metadata says which way it was made. ``RuntimeError`` if the error exceeds 1e-10."""
    unitary = np.asarray(unitary, dtype=complex)
    rng = np.random.default_rng(seed)
    best, least = None, np.inf

    def finish(sub, order, route):
        circuit = QuantumCircuit(3, metadata={"route": route})
        circuit.compose(sub, qubits=order, inplace=True)
        return circuit, distance(circuit, unitary)

    controlled = [(order, sub) for order in PIVOTS for sub in _controlled(_permute(unitary, order))]
    for order, sub in sorted(controlled, key=lambda item: item[1].count_ops().get("cx", 0)):
        circuit, error = finish(sub, order, "controlled")
        if error < 1e-12:
            return circuit
    for order in itertools.islice(itertools.cycle(PIVOTS), draws):
        for route, point in _candidates(_permute(unitary, order), rng):
            point = _polish(point) if point.gap() < 0.1 else point
            if point.gap() < 1e-9:
                circuit, error = finish(_circuit(point), order, route)
                if error < least:
                    best, least = circuit, error
                if least < 1e-12:
                    return best
    if least > 1e-10:
        raise RuntimeError("no circuit found")
    return best


if __name__ == "__main__":
    import time

    from qiskit.circuit.library import CCXGate, CSwapGate

    rng = np.random.default_rng(0)
    gauss = rng.normal(size=(2, 8, 8))
    fredkin = Operator(CSwapGate()).reverse_qargs().data
    targets = {
        "random": np.linalg.qr(gauss[0] + 1j * gauss[1])[0],
        "Toffoli": Operator(CCXGate()).reverse_qargs().data,
        "Fredkin times exp(1e-7 i H)": scipy.linalg.expm(1e-7j * (gauss[0] + gauss[0].T)) @ fredkin,
    }
    for name, target in targets.items():
        start = time.perf_counter()
        circuit = synthesize(target, seed=1)
        print(
            f"{name}: {circuit.count_ops().get('cx', 0)} CNOTs ({circuit.metadata['route']}), "
            f"error {distance(circuit, target):.0e}, {time.perf_counter() - start:.2f} s"
        )
