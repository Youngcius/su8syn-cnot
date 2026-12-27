"""Fifteen CNOTs for a three-qubit unitary, by linear algebra and three equations in four real unknowns.

It builds on ``sixteen.py``, from which it takes the frames, the cosine-sine decomposition and the two-qubit gates.
Qubit 0 is the first tensor factor; the pivot is one of the qubits, ``b, c`` are the other two.

1. As for sixteen CNOTs, single-qubit gates on the pivot turn ``U`` into ``U' = diag(L0, L1) M diag(R0, R1)``, and
   ``V = L0 L1^†`` and ``W = R0^† R1`` must have paired spectra ``e^{iφ}{e^{±iu}, e^{±iv}}``. The two outer
   multiplexors then take 2 CNOTs each, and a block-diagonal gate ``diag(K0, K1)`` is left between them.
2. New: ``K0^† K1`` must have a paired spectrum as well. It is then a product of two conjugates of ``P = Z⊗I`` instead
   of three, and ``diag(K0, K1)`` takes 1 + 1 + 2 + 1 + 2 = 7 CNOTs instead of 8, in closed form (``_seven``).
3. New: a cosine of the decomposition may be negative if the corresponding column of ``L0`` and row of ``R1`` change
   sign. The eight choices give different ``V`` and ``W``. Next to Toffoli and Fredkin the solutions with an odd number
   of minus signs are far from singular blocks, while those without minus signs are not.

The total is 2 + 2 + 7 + 2 + 2 = 15. The three equations are solved by Newton's method from random frames, in double
precision or, for targets very close to special gates, in 50 digits. That a solution exists for every target is not
proved, in contrast to sixteen CNOTs; the circuit is checked against the target before it is returned.
"""

from __future__ import annotations

import dataclasses
import itertools

import mpmath
import numpy as np
import scipy.linalg
from qiskit import QuantumCircuit

from . import sixteen as base
from .sixteen import distance

I2 = np.eye(2)
SIGNS = np.array([(1, *rest) for rest in itertools.product((1, -1), repeat=3)])  # of the cosines, up to a common sign
EVEN, ODD = SIGNS[SIGNS.prod(axis=1) > 0], SIGNS[SIGNS.prod(axis=1) < 0]


# --- The three conditions -------------------------------------------------------------------------------------------


def _pairs(values: np.ndarray, choice):
    """``((i, j), (k, m), gap, centre)`` with ``gap = arg(λi λj / λk λm)``: neighbours on the circle form the pairs.
    Of the two ways to do so, ``choice`` takes the one with the smaller gap (None), the one with the shorter arcs
    ("short"), or the one with an arc whose centre is next to a given angle, which then is the first."""
    order = np.argsort(np.angle(values))
    t = np.angle(values)[order]
    centres = [(t[k] + t[(k + 1) % 4] + 2 * np.pi * (k == 3)) / 2 for k in range(4)]
    if choice is None:
        k = min((0, 1), key=lambda k: abs(base._wrap(2 * (centres[k] - centres[k + 2]))))
    elif choice == "short":
        k = 0 if t[1] - t[0] + t[3] - t[2] < np.pi else 1
    else:
        k = max(range(4), key=lambda k: np.cos(centres[k] - choice))
    other = (k + 2) % 4
    gap = base._wrap(2 * (centres[k] - centres[other]))
    return (order[k], order[(k + 1) % 4]), (order[other], order[(other + 1) % 4]), gap, centres[k]


def _split(matrix: np.ndarray, flip: bool, choice):
    """``E``, ``Δ``, ``(p, q, r)`` with ``E Δ² E^† = T`` as in ``sixteen._paired_root``, then the gap and the centre.
    ``flip`` exchanges the eigenvalues of the second pair, which gives another circuit."""
    values, vectors = base._eig(matrix)
    (i, j), (k, m), gap, centre = _pairs(values, choice)
    k, m = (m, k) if flip else (k, m)
    t, middle = np.angle(values), centre - gap / 4
    u, w = base._wrap(t[i] - middle), base._wrap(t[k] - middle)
    p, q, r = middle / 2, (u + w) / 4, (u - w) / 4
    delta = np.exp(1j * np.array([p + q + r, p + q - r, p - q - r, p - q + r]))
    return (vectors[:, [i, k, j, m]], delta, (p, q, r)), gap, centre


@dataclasses.dataclass
class _State:
    """Frames, what the circuit needs, the three gaps, and the centres that identify the pairings."""

    point: base._Point
    left: tuple
    right: tuple
    k0: np.ndarray
    k1: np.ndarray
    gaps: np.ndarray
    centres: tuple

    @property
    def gap(self) -> float:
        return np.abs(self.gaps).max()


def _state(point: base._Point, flips, choices) -> _State:
    left, gap_v, centre_v = _split(point.v, flips[0], choices[0])
    right, gap_w, centre_w = _split(point.w, flips[1], choices[1])
    k0, k1, gap, centre = _middle(point, left, right, choices[2])
    return _State(point, left, right, k0, k1, np.array([gap_v, gap_w, gap]), (centre_v, centre_w, centre))


def _middle(point: base._Point, left: tuple, right: tuple, choice):
    """``K0`` and ``K1`` of the gate between the outer multiplexors, with the gap and the centre of ``K0^† K1``."""
    f_left = left[1][:, None] * (left[0].conj().T @ point.l1)
    f_right = (point.r1 @ right[0]) * right[1].conj()
    k0 = f_left * (point.cos + 1j * point.sin) @ f_right
    k1 = base.ZZ_PHASES[:, None] * (f_left * (point.cos - 1j * point.sin) @ f_right) * base.ZZ_PHASES
    *_, gap, centre = _pairs(np.linalg.eigvals(k0.conj().T @ k1), choice)
    return k0, k1, gap, centre


def _newton(unitary, x, y, signs, flips, choices, steps: int = 40) -> _State:
    """Gauss-Newton for the three gaps in the four real parameters of ``x`` and ``y``."""
    root = np.sqrt(np.linalg.det(unitary) + 0j)

    def moved(step, choices):
        frames = (base._unit(v + (a + 1j * b) * base._orthogonal(v)) for v, a, b in ((x, *step[:2]), (y, *step[2:])))
        point = base._point(unitary, *frames, root)
        point = dataclasses.replace(point, l0=point.l0 * signs, r1=signs[:, None] * point.r1, cos=point.cos * signs)
        return _state(point, flips, choices)

    def sizes(state):
        return np.append(np.abs(state.point.cos), state.point.sin)

    def differences(scale):
        """The Jacobian, and the distance at which a block becomes singular if cosines and sines go on linearly."""
        angles = np.sort(np.arctan2(now.point.sin, np.abs(now.point.cos)))
        spread = max(np.diff(angles).min(), 1e-16)  # limits the accuracy of the singular vectors
        h = np.clip((1e-16 / spread) ** (1 / 3), 1e-5, 1e-2) * scale
        ends = [(moved(e, now.centres), moved(-e, now.centres)) for e in h * np.eye(4)]
        slopes = np.linalg.norm([sizes(plus) - sizes(minus) for plus, minus in ends], axis=0) / (2 * h)
        reach = (np.maximum(sizes(now), 1e-15) / np.maximum(slopes, 1e-15)).min()
        return base._wrap(np.array([plus.gaps - minus.gaps for plus, minus in ends])).T / (2 * h), min(reach, 1)

    now, stretch = moved(np.zeros(4), choices), 1.0
    for _ in range(steps):
        if now.gap < 2e-15:
            break
        smallest = max(sizes(now).min(), 1e-15)
        scale = min(stretch * smallest, 1)
        jacobian, reach = differences(scale)
        if reach > 10 * scale:  # blocks that are nearly singular in all frames, as for SWAP
            scale = reach
            jacobian, reach = differences(scale)
        scale = min(scale, reach)
        stretch = max(scale / smallest, 1)
        norms = np.maximum(np.linalg.norm(jacobian, axis=1), 1e-300)
        step = -np.linalg.lstsq(jacobian / norms[:, None], now.gaps / norms, rcond=1e-6)[0]
        step *= min(1, 0.5 * scale / max(np.linalg.norm(step), 1e-300))
        for part in (1, 0.5, 0.25, 0.1, 0.03):
            trial = moved(part * step, now.centres)
            if np.linalg.norm(trial.gaps / norms) < (1 - 1e-3 * part) * np.linalg.norm(now.gaps / norms):
                now, x, y = trial, trial.point.fx[:, 0], trial.point.fy[0]
                break
        else:
            break
    return now


# --- The same equations in 50 digits --------------------------------------------------------------------------------
# At a distance ε from gates such as Toffoli and SWAP some cosines, sines or differences of angles are of order ε. The
# singular vectors then have errors of 1e-16/ε in double precision, and Newton's method stops at gaps of that size.

DIGITS = 50
_number = np.frompyfunc(lambda z: mpmath.mpmathify(complex(z)), 1, 1)
_conj = np.frompyfunc(mpmath.conj, 1, 1)
_ZZ = _number(base.ZZ_PHASES)


def _array(matrix) -> np.ndarray:
    return np.array(matrix.tolist(), dtype=object)


def _dagger(matrix: np.ndarray) -> np.ndarray:
    return _conj(matrix.T)


def _norm(v):
    return mpmath.sqrt(sum(abs(z) ** 2 for z in v))


def _precise_unitary(matrix: np.ndarray) -> np.ndarray:
    matrix = _number(matrix)
    for _ in range(3):  # each step squares the distance to a unitary matrix
        matrix = matrix.dot(3 * _number(np.eye(len(matrix))) - _dagger(matrix).dot(matrix)) / 2
    return matrix


def _precise_split(matrix: np.ndarray, flip: bool, choice):
    """``_split`` in 50 digits; the pairing is found in double precision."""
    # the Schur form of a unitary matrix is diagonal, and its vectors are orthogonal also for equal eigenvalues
    vectors, triangle = map(_array, mpmath.schur(mpmath.matrix(matrix.tolist())))
    values = np.array([z / abs(z) for z in np.diag(triangle)])
    (i, j), (k, m), _, centre = _pairs(values.astype(complex), choice)
    gap = mpmath.arg(values[i] * values[j] * mpmath.conj(values[k] * values[m]))
    k, m = (m, k) if flip else (k, m)
    half = mpmath.arg(values[i] * values[j]) / 2
    middle = half + mpmath.pi * mpmath.nint((centre - half) / mpmath.pi) - gap / 4
    u, w = (mpmath.arg(values[n] * mpmath.expj(-middle)) for n in (i, k))
    p, q, r = middle / 2, (u + w) / 4, (u - w) / 4
    delta = np.array([mpmath.expj(s) for s in (p + q + r, p + q - r, p - q - r, p - q + r)])
    return (vectors[:, [i, k, j, m]], delta, (p, q, r)), gap, centre


def _precise_state(unitary: np.ndarray, x: np.ndarray, y: np.ndarray, signs, flips, choices) -> _State:
    fx, fy = (np.array([v, [-mpmath.conj(v[1]), mpmath.conj(v[0])]]) for v in (x, y))
    fx, eye = fx.T, _number(base.I4)
    turned = np.kron(fy, eye).dot(unitary).dot(np.kron(fx, eye))
    a, b, c, d = turned[:4, :4], turned[:4, 4:], turned[4:, :4], turned[4:, 4:]
    vectors = _array(mpmath.eighe(mpmath.matrix(_dagger(a).dot(a).tolist()))[1])[:, ::-1]
    left, right = a.dot(vectors), c.dot(vectors)
    cos, sin = (np.array([_norm(v) for v in m.T]) for m in (left, right))
    l0, l1 = left / cos, -1j * right / sin
    r1 = np.where(cos > sin, (_dagger(l1).dot(d)).T / cos, (_dagger(l0).dot(b)).T / (1j * sin)).T
    signs = _number(signs)
    point = base._Point(fx, fy, l0 * signs, l1, _dagger(vectors), signs[:, None] * r1, cos * signs, sin, 1, 1)
    left, gap_v, centre_v = _precise_split(point.l0.dot(_dagger(l1)), flips[0], choices[0])
    right, gap_w, centre_w = _precise_split(vectors.dot(point.r1), flips[1], choices[1])
    f_left = left[1][:, None] * _dagger(left[0]).dot(l1)
    f_right = point.r1.dot(right[0]) * _conj(right[1])
    k0 = (f_left * (point.cos + 1j * sin)).dot(f_right)
    k1 = _ZZ[:, None] * (f_left * (point.cos - 1j * sin)).dot(f_right) * _ZZ
    _, gap, centre = _precise_split(_dagger(k0).dot(k1), False, choices[2])
    return _State(point, left, right, k0, k1, np.array([gap_v, gap_w, gap]), (centre_v, centre_w, centre))


def _precise_newton(unitary, x, y, signs, flips, choices, steps: int = 30) -> _State | None:
    """Gauss-Newton with the lengths of the Newton steps as the measure of progress, which does not depend on the scales
    of the equations. The result is rounded to double precision."""
    with mpmath.workdps(DIGITS):
        unitary, h = _precise_unitary(unitary), mpmath.mpf(10) ** -14
        x, y = (_number(v) / _norm(_number(v)) for v in (x, y))
        now = _precise_state(unitary, x, y, signs, flips, choices)

        def moved(step):
            x, y = now.point.fx, now.point.fy.T
            x = x[:, 0] + (step[0] + 1j * step[1]) * x[:, 1]
            y = y[:, 0] + (step[2] + 1j * step[3]) * y[:, 1]
            return _precise_state(unitary, x / _norm(x), y / _norm(y), signs, flips, now.centres)

        for _ in range(steps):
            if now.gap < 1e-20:
                break
            jacobian = np.array([(moved(h * e).gaps - now.gaps) / h for e in np.eye(4, dtype=int)]).T
            inverse = jacobian.T.dot(_array(mpmath.inverse(mpmath.matrix(jacobian.dot(jacobian.T).tolist()))))
            step = -inverse.dot(now.gaps)
            length = _norm(step)
            part = min(1, 0.5 / length)
            while part > 1e-4:
                trial = moved(part * step)
                if _norm(inverse.dot(trial.gaps)) < (1 - part / 4) * length:
                    break
                part /= 3
            else:
                return None
            now = trial

        def rounded(matrix):
            return matrix.astype(complex)

        matrices = (rounded(getattr(now.point, name)) for name in ("fx", "fy", "l0", "l1", "r0", "r1"))
        point = base._Point(*matrices, rounded(now.point.cos).real, rounded(now.point.sin).real, 1, 1)
        left, right = ((rounded(e), rounded(delta), tuple(map(float, pqr))) for e, delta, pqr in (now.left, now.right))
        return _State(point, left, right, rounded(now.k0), rounded(now.k1), now.gaps.astype(float), now.centres)


# --- Circuits -------------------------------------------------------------------------------------------------------


def _seven(k0: np.ndarray, k1: np.ndarray, centre: float) -> tuple[list[np.ndarray], float]:
    """``G1, G2, G3`` and ``φ`` with ``K0 = G3 G2 G1`` and ``K1 = e^{iφ} G3 P G2 P G1``, if ``K0^† K1`` has a paired
    spectrum. ``G1`` takes one CNOT, ``G2`` and ``G3`` take two. This is ``sixteen._multiplexor`` without its first
    factor: ``K0^† K1 = e^{iφ} R3 R2`` with ``Rj = Mj^† P Mj``, ``M2 = G1`` and ``M3 = G2 G1``. The angle ``centre``
    of a pair of eigenvalues tells ``φ`` from ``φ + π/2``."""
    phase = np.linalg.det(k0.conj().T @ k1) ** 0.25
    if abs((phase * np.exp(-1j * centre)).real) < 0.7:  # the pairs are λ, λ' with λ λ' = e^{2iφ}
        phase = 1j * phase
    x = k0.conj().T @ k1 / phase
    six = base.SIX
    kept, *turned = base._planes(np.einsum("jab,ac,kcd,bd->jk", six.conj(), x, six, x, optimize=True).real / 4)
    # e is on b and orthogonal to the plane kept; the plane of R2 is spanned by its projections on the two others
    e = np.append(np.linalg.svd(kept[:3].T)[2][2], np.zeros(3))
    first, second = (
        shadow / np.linalg.norm(shadow) if np.linalg.norm(shadow) > 1e-13 else plane[:, 0]
        for plane, shadow in ((plane, plane @ (plane.T @ e)) for plane in turned)
    )
    a = (first @ e) * second - (second @ e) * first
    r2 = 1j * np.tensordot(e, six, 1) @ np.tensordot(a, six, 1).conj().T
    r3 = x @ r2
    f = a[:3] if np.linalg.norm(a[:3]) > 1e-13 else np.linalg.svd(e[None, :3])[2][1]
    f = base._unit(f - (f @ e[:3]) * e[:3])
    cosine, sine = a[:3] @ f, np.linalg.norm(a[3:])
    on_c = base._to_z(a[3:] / sine) if sine > 1e-14 else I2
    on_b = base._to_z(np.array([sine, 0, -cosine]))
    m2 = np.kron(on_b, I2) @ base.CZ @ np.kron(base._to_xy(e[:3], f), on_c)
    m3 = base._special(np.linalg.eigh(-(r3 + r3.conj().T) / 2)[1].conj().T)
    middle, last = base._special(m3 @ m2.conj().T), base._special(k0 @ m3.conj().T)

    def commuting(v):
        return scipy.linalg.block_diag(np.tensordot(v, base.QUATERNIONS, 1), I2)

    def twists(v):
        return [base._twist(commuting(v) @ middle, 1)[0], base._twist(last @ commuting(v).conj().T, 1)[0]]

    w = commuting(base._common_zero(twists, 4))
    return [m2, w @ m3 @ m2.conj().T, k0 @ m3.conj().T @ w.conj().T], np.angle(phase)


def _circuit(state: _State) -> QuantumCircuit:
    """Fifteen CNOTs, for frames that meet the three conditions."""
    (e_left, _, (p2, q2, r2)), (e_right, _, (p, q, r)) = state.left, state.right
    zz, z = base._zz, base._z
    first, last = base._zz_angle(e_right.conj().T), base._zz_angle(e_left.conj().T)
    gates, phase = _seven(zz(last) @ state.k0 @ zz(-first), zz(last) @ state.k1 @ zz(-first), state.centres[2])
    circuit = QuantumCircuit(3)
    base._single(circuit, state.point.fx.conj().T, 0)
    base._pair(circuit, zz(first) @ e_right.conj().T, 2)
    z(circuit, -p), circuit.cx(1, 0), z(circuit, -q), circuit.cx(2, 0), z(circuit, -r)
    circuit.h(0)
    for k, (gate, most) in enumerate(zip(gates, (1, 2, 2), strict=True)):
        if k:
            circuit.h(1), circuit.cx(0, 1), circuit.h(1)
        base._pair(circuit, gate, most)
    circuit.rz(phase, 0)
    circuit.global_phase += phase / 2
    circuit.h(0)
    z(circuit, r2), circuit.cx(2, 0), z(circuit, q2), circuit.cx(1, 0), z(circuit, p2)
    base._pair(circuit, e_left @ zz(-last), 2)
    base._single(circuit, state.point.fy.conj().T, 0)
    return circuit


def synthesize(unitary, seed=None, starts: int = 24, precise: int = 300) -> QuantumCircuit:
    """A circuit of at most 15 CNOTs and of single-qubit gates whose matrix is ``unitary`` up to a phase; qubit 0 is the
    first tensor factor. Newton's method runs from ``starts`` random frames in double precision and then, if needed,
    from ``precise`` more in 50 digits. The metadata of the circuit holds the route and the number of starts.
    ``RuntimeError`` if no circuit with an error below 1e-12 is found."""
    unitary = np.asarray(unitary, dtype=complex)
    rng = np.random.default_rng(seed)

    def finish(sub, order, route, start=0):
        circuit = QuantumCircuit(3, metadata={"route": route, "starts": start})
        circuit.compose(sub, qubits=order, inplace=True)
        return circuit, distance(circuit, unitary)

    controlled = [(order, sub) for order in base.PIVOTS for sub in base._controlled(base._permute(unitary, order))]
    for order, sub in sorted(controlled, key=lambda item: item[1].count_ops().get("cx", 0)):
        circuit, error = finish(sub, order, "controlled")
        if error < 1e-12:
            return circuit
    for start in range(starts + precise):
        order = base.PIVOTS[start // 2 % 3]
        signs, choices = ((EVEN, (None, None, None)), (ODD, ("short", "short", None)))[start % 2]
        signs, flips = signs[rng.integers(4)], rng.integers(2, size=2)
        target, x, y = base._permute(unitary, order), base._random(rng), base._random(rng)
        try:
            state, route = _newton(target, x, y, signs, flips, choices), "Newton"
            if start >= starts:
                x, y = state.point.fx[:, 0], state.point.fy[0]
                state, route = _precise_newton(target, x, y, signs, flips, state.centres), "Newton in 50 digits"
        except (np.linalg.LinAlgError, ZeroDivisionError, RuntimeError):  # singular or not converged
            continue
        if state is not None and state.gap < 1e-8:
            circuit, error = finish(_circuit(state), order, route, start + 1)
            if error < 1e-12:
                return circuit
    raise RuntimeError("no circuit found")


if __name__ == "__main__":
    import time

    from scipy.stats import unitary_group

    for seed in range(5):
        target = unitary_group.rvs(8, random_state=seed)
        begin = time.perf_counter()
        circuit = synthesize(target, seed=0)
        seconds, error = time.perf_counter() - begin, distance(circuit, target)
        print(f"random {seed}: {circuit.count_ops()['cx']} CNOTs, error {error:.0e}, {seconds:.2f} s")
