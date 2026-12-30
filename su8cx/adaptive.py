"""Adaptive search: the list of CNOTs is searched for, and the single-qubit gates are fitted numerically.

Circuits grow by one CNOT at a time, each followed by free single-qubit gates on its two qubits, and are fitted to the
target until one reaches it: the A* search of QSearch (Davis et al., QCE 2020), which commits to a prefix from time to
time as LEAP does (Smith et al., ACM TQC 2023). The number of CNOTs thus adapts to the target. It is often the smallest
one known, but not always, and it is not proved to be the smallest possible.

The fit is a Levenberg-Marquardt iteration in the tangent space. Single-qubit gates are kept as matrices and moved by
rotations ``exp(-i v·σ)`` from the left, so that no point is singular, as those of Euler angles are.
"""

from __future__ import annotations

import heapq
import itertools

import numpy as np
from qiskit import QuantumCircuit

from .sixteen import checked, circuit_matrix
from .two_qubit import _single

PAIRS = ((0, 1), (0, 2), (1, 2))  # the direction of a CNOT is free, as single-qubit gates reverse it
_GREED = 10.0  # weight of the distance against the number of CNOTs, as in BQSKit
_FLOOR = 1e-13  # Frobenius distance at which a fit is as exact as the matrix products are
_MAX_STEPS = 200
_STALL, _PATIENCE = 1e-3, 8  # a descent ends after so many steps in a row that gain less
_CLOSE, _KICKS = 1e-4, 6  # distance below which a descent that stalls is restarted, and how often

_PAULIS = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
_CNOT = np.eye(4)[[0, 1, 3, 2]]
_UPPER, _DIAGONAL = np.triu_indices(8, 1), np.diag_indices(8)


def _embed(matrices: np.ndarray, pair: tuple[int, int]) -> np.ndarray:
    """Matrices ``(n, 4, 4)`` on two qubits as matrices ``(n, 8, 8)`` on the three."""
    order = [*pair, 3 - sum(pair)]
    full = np.einsum("nij,kl->nikjl", matrices, np.eye(2)).reshape(-1, *[2] * 6)
    axes = [order.index(q) for q in range(3)]
    return full.transpose(0, *(1 + a for a in axes), *(4 + a for a in axes)).reshape(-1, 8, 8)


#: For each pair, the linear map from the entries of ``u ⊗ v`` to those of ``(u ⊗ v) CNOT`` on the three qubits.
_LAYER = {p: _embed(np.eye(16).reshape(16, 4, 4) @ _CNOT, p).reshape(16, 64) for p in PAIRS}
#: The Pauli matrices on each qubit, which generate the rotations of its gates.
_ON = [np.array([np.kron(np.kron(np.eye(2**q), p), np.eye(2 ** (2 - q))) for p in _PAULIS]) for q in range(3)]
_FIRST = np.concatenate(_ON)
_BEHIND = {(a, b): np.concatenate([_ON[a], _ON[b]]) for a, b in PAIRS}


def _rotation(vectors: np.ndarray) -> np.ndarray:
    """``exp(-i v·σ)`` for vectors ``(n, 3)``."""
    angle = np.linalg.norm(vectors, axis=-1)[:, None, None]
    return np.cos(angle) * np.eye(2) - 1j * np.sinc(angle / np.pi) * np.tensordot(vectors, _PAULIS, 1)


def _vector(matrices: np.ndarray) -> np.ndarray:
    """Real coordinates ``(n, 64)`` of Hermitian matrices ``(n, 8, 8)``, with the same norm."""
    upper = np.sqrt(2) * matrices[:, _UPPER[0], _UPPER[1]]
    return np.concatenate([matrices[:, _DIAGONAL[0], _DIAGONAL[1]].real, upper.real, upper.imag], axis=1)


def _random(count: int, rng: np.random.Generator) -> np.ndarray:
    """``count`` random single-qubit gates."""
    return _rotation(rng.normal(size=(count, 3)))


def _linearize(target: np.ndarray, pairs: tuple, gates: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """The distance of a circuit from ``target`` and its Gauss-Newton system.

    ``gates`` are the single-qubit gates, those of the three qubits and then two behind each CNOT. The distance is the
    Frobenius norm of the difference for the best global phase. Rotations by ``δ`` multiply the matrix of the circuit
    from the right by ``exp(-i Σ δ_j A_j)``. The system is ``Σ δ_j A_j = h``, where ``exp(-i h)`` is what is missing;
    residual and Jacobian are ``h`` and the ``A_j`` in real coordinates.
    """
    product = np.kron(np.kron(gates[0], gates[1]), gates[2])
    columns = [product.conj().T @ _FIRST @ product]
    both = np.einsum("nij,nkl->nikjl", gates[3::2], gates[4::2]).reshape(-1, 16)
    for pair, entries in zip(pairs, both, strict=True):
        product = (entries @ _LAYER[pair]).reshape(8, 8) @ product
        columns.append(product.conj().T @ _BEHIND[pair] @ product)
    ratio = product.conj().T @ target
    ratio = ratio * np.exp(-1j * np.angle(np.trace(ratio)))  # = exp(-i h)
    error = float(np.linalg.norm(ratio - np.eye(8)))
    return error, _vector(0.5j * (ratio - ratio.conj().T)[None])[0], _vector(np.concatenate(columns)).T


def _descend(target: np.ndarray, pairs: tuple, gates: np.ndarray) -> tuple[np.ndarray, float]:
    """Levenberg-Marquardt iteration from ``gates``."""
    error, residual, jacobian = _linearize(target, pairs, gates)
    damping, growth, slow = 1e-2, 2.0, 0
    for _ in range(_MAX_STEPS):
        if error < _FLOOR:
            break
        gram = jacobian @ jacobian.T
        gram[np.diag_indices(64)] += damping
        step = jacobian.T @ np.linalg.solve(gram, residual)
        trial = _rotation(step.reshape(-1, 3)) @ gates
        result = _linearize(target, pairs, trial)
        if result[0] < error:
            predicted = residual @ residual - np.sum((residual - jacobian @ step) ** 2)
            gain = min(1.0, (error**2 - result[0] ** 2) / max(predicted, 1e-300))
            slow = slow + 1 if error - result[0] < _STALL * error else 0
            gates, (error, residual, jacobian) = trial, result
            damping, growth = max(1e-9, damping * max(1 / 3, 1 - (2 * gain - 1) ** 3)), 2.0
            if slow == _PATIENCE:
                break
        elif error < 1e-10 or damping > 1e8:  # rounding decides, or no step helps
            break
        else:
            damping, growth = damping * growth, 2 * growth
    return gates, error


def _fit(target: np.ndarray, pairs: tuple, gates: np.ndarray) -> tuple[np.ndarray, float]:
    """The single-qubit gates that a descent from ``gates`` reaches, and their distance.

    Where the CNOTs only just reach the target, the derivatives vanish in some directions and the descent stops at a
    small distance; it is then restarted from slightly perturbed gates.
    """
    gates, error = _descend(target, pairs, gates)
    rng = np.random.default_rng(0)
    for _ in range(_KICKS):
        if not _FLOOR <= error < _CLOSE:
            break
        other = _descend(target, pairs, _rotation(np.sqrt(error) * rng.normal(size=(len(gates), 3))) @ gates)
        if other[1] < error:
            gates, error = other
    return gates, error


def _fit_randomly(target, pairs: tuple, accuracy: float, starts: int, rng) -> tuple[np.ndarray, float]:
    """The best fit from up to ``starts`` random points."""
    best = None
    for _ in range(starts):
        found = _fit(target, pairs, _random(3 + 2 * len(pairs), rng))
        if best is None or found[1] < best[1]:
            best = found
        if best[1] <= accuracy:
            break
    return best


def _search(target, allowed, accuracy: float, most: int, window: int | None, starts: int, rng):
    """The CNOTs and single-qubit gates of a circuit that reaches ``target``, or None."""
    counter = itertools.count()  # breaks ties in the frontier
    gates, least = _fit_randomly(target, (), accuracy, max(starts, 4), rng)
    if least <= accuracy:
        return (), gates
    frontier = [(0.0, next(counter), (), gates)]
    committed = 0  # number of CNOTs at the last commitment
    while frontier:
        _, _, parent, inherited = heapq.heappop(frontier)
        for pair in allowed:
            pairs = (*parent, pair)
            gates, error = _fit(target, pairs, np.concatenate([inherited, _random(2, rng)]))
            if starts > 1 and error > accuracy:
                other = _fit_randomly(target, pairs, accuracy, starts - 1, rng)
                gates, error = min((gates, error), other, key=lambda found: found[1])
            if error <= accuracy:
                return _shortened(target, pairs, gates, accuracy, max(starts, 2), rng)
            if error < least:
                least = error
                if window is not None and len(pairs) >= committed + window:
                    committed = len(pairs)
                    frontier.clear()
            if len(pairs) < most:
                fidelity = max(0.0, 1 - error**2 / 16)
                estimate = len(pairs) + _GREED * np.sqrt(1 - fidelity**2)
                heapq.heappush(frontier, (estimate, next(counter), pairs, gates))
    return None


def _shortened(target, pairs: tuple, gates: np.ndarray, accuracy: float, starts: int, rng):
    """A circuit without the CNOTs that the rest can do without.

    The fit of CNOTs that just reach the target fails from many starting points, so that the search sometimes passes
    the shortest circuit and finds one with a CNOT too many.
    """
    position = len(pairs) - 1
    while position >= 0:
        fewer = pairs[:position] + pairs[position + 1 :]
        found, error = _fit_randomly(target, fewer, accuracy, starts, rng)
        if error <= accuracy:
            pairs, gates = fewer, found
        position = min(position, len(pairs)) - 1
    return pairs, gates


def _circuit(pairs: tuple, gates: np.ndarray) -> QuantumCircuit:
    circuit = QuantumCircuit(3)
    for qubit in range(3):
        _single(circuit, gates[qubit], qubit)
    for k, pair in enumerate(pairs):
        circuit.cx(*pair)
        for i, qubit in enumerate(pair):
            _single(circuit, gates[3 + 2 * k + i], qubit)
    return circuit


def _allowed(coupling_map) -> list[tuple[int, int]]:
    if coupling_map is None:
        return list(PAIRS)
    pairs = sorted({(min(pair), max(pair)) for pair in coupling_map})
    if not pairs or not set(pairs) <= set(PAIRS):
        raise ValueError(f"expected pairs of the qubits 0, 1 and 2, got {pairs}")
    return pairs


def synthesize(
    unitary,
    seed=None,
    *,
    coupling_map=None,
    accuracy: float = 1e-10,
    max_cnots: int = 30,
    window: int | None = 5,
    starts: int = 1,
) -> QuantumCircuit:
    """A circuit of CNOTs and ``u`` gates whose matrix is ``unitary``, global phase included, with as few CNOTs as the
    search finds; qubit 0 is the first tensor factor. ``RuntimeError`` if none with at most ``max_cnots`` is found.

    ``coupling_map`` has the pairs of qubits that CNOTs may act on, by default all three. ``accuracy`` is the Frobenius
    distance up to which a circuit counts as the target. Once the best circuit so far has ``window`` more CNOTs than at
    the last commitment, the search commits to it and forgets all others; ``None`` never commits, which finds fewer
    CNOTs at times but takes a time that grows exponentially with their number. ``starts`` is the number of starting
    points for the fit of each list of CNOTs.
    """
    unitary, allowed = checked(unitary), _allowed(coupling_map)
    found = _search(unitary, allowed, accuracy, max_cnots, window, starts, np.random.default_rng(seed))
    if found is None:
        raise RuntimeError(f"no circuit with at most {max_cnots} CNOTs found")
    circuit = _circuit(*found)
    circuit.global_phase += np.angle(np.vdot(circuit_matrix(circuit), unitary))
    return circuit
