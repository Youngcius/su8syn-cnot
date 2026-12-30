"""The canonical (KAK) decomposition of a two-qubit gate and its circuit of at most three CNOTs.

Every ``U`` in U(4) is ``e^{iφ} (a1 ⊗ a2) Can(x, y, z) (b1 ⊗ b2)`` with single-qubit gates, ``Can(x, y, z) =
exp(-i (x XX + y YY + z ZZ))``, and coordinates in the Weyl chamber ``π/4 >= x >= y >= |z|``, ``z >= 0`` if ``x = π/4``.
The gate takes three CNOTs, two if ``z = 0``, one if ``(x, y, z) = (π/4, 0, 0)``, and none if ``x = 0`` (Vatan and
Williams, arXiv:quant-ph/0308006).

Taken from the package CartanQ and shortened. Qiskit's ``TwoQubitBasisDecomposer`` is not used: by default it rounds a
gate next to a special gate to that gate, with an infidelity of up to 1e-9.
"""

from __future__ import annotations

from itertools import pairwise
from typing import NamedTuple

import numpy as np
from qiskit import QuantumCircuit
from qiskit.synthesis import OneQubitEulerDecomposer

I2 = np.eye(2, dtype=complex)
X, Y, Z = PAULIS = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)
_EULER = OneQubitEulerDecomposer("U")

# The magic basis: SU(2) ⊗ SU(2) becomes SO(4) in it, and XX, YY and ZZ are diagonal, with these eigenvalues.
_MAGIC = np.array([[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]]) / np.sqrt(2)
_SIGNS = np.array([np.diag(_MAGIC.conj().T @ np.kron(p, p) @ _MAGIC).real for p in PAULIS])
_MIXING = np.random.default_rng(251106746).uniform(0, np.pi, size=24)
# Coordinates closer than _WALL to a wall of the Weyl chamber are put on it, and branch cuts are kept _CUT away from the
# values of gates such as CNOT and SWAP. Then round-off in the matrix does not change which gates are returned.
_WALL, _CUT = 1e-14, 1e-9


class KAK(NamedTuple):
    """``e^{iφ} (a1 ⊗ a2) Can(x, y, z) (b1 ⊗ b2)``, without the phase."""

    a1: np.ndarray
    a2: np.ndarray
    coordinates: tuple[float, float, float]
    b1: np.ndarray
    b2: np.ndarray


def canonical_gate(x: float, y: float, z: float) -> np.ndarray:
    return _MAGIC * np.exp(-1j * (np.array([x, y, z]) @ _SIGNS)) @ _MAGIC.conj().T


def _angle(z):
    """``numpy.angle``, except that a negative number has the angle π whatever the sign of its imaginary round-off."""
    angle = np.angle(z)
    return np.where(angle <= -np.pi + _CUT, angle + 2 * np.pi, angle)


def _basis(vectors: np.ndarray) -> np.ndarray:
    """An orthonormal basis of the span of orthonormal columns that depends on the span alone: one after the other, the
    longest projection of a standard basis vector onto what is left of the space."""
    projector, basis = vectors @ vectors.T, np.empty_like(vectors)
    for k in range(vectors.shape[1]):
        lengths = np.sqrt(np.clip(np.diag(projector), 0, None))
        pivot = int(np.argmax(lengths > lengths.max() - 1e-6))
        basis[:, k] = projector[:, pivot] / lengths[pivot]
        projector = projector - np.outer(basis[:, k], basis[:, k])
    return basis


def _diagonalize(s: np.ndarray) -> np.ndarray:
    """``p`` in SO(4) with ``p^T s p`` diagonal, for a symmetric unitary ``s``. Its real and imaginary part commute, so
    a generic combination of them has the same eigenvectors; several are tried in case of accidental degeneracies."""
    best, least = None, np.inf
    for angle in _MIXING:
        mix = np.cos(angle) * s.real + np.sin(angle) * s.imag
        p = np.linalg.eigh((mix + mix.T) / 2)[1]
        d = p.T @ s @ p
        off = np.linalg.norm(d - np.diag(np.diag(d)))
        if off < least:
            best, least = p, off
        if off < 1e-14:
            break
    if least > 1e-8:
        raise np.linalg.LinAlgError("failed to diagonalize a symmetric unitary matrix")
    phases = _angle(np.sum(best * (s @ best), axis=0))
    order = np.argsort(phases)
    phases, best = phases[order], best[:, order]
    bounds = [0, *(k for k in range(1, 4) if phases[k] - phases[k - 1] > 4 * _WALL), 4]
    p = np.hstack([_basis(best[:, i:j]) for i, j in pairwise(bounds)])
    if np.linalg.det(p) < 0:
        p[:, 0] *= -1
    return p


def _factors(product: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``a, b`` in SU(2) with ``a ⊗ b = product`` up to a phase."""
    left, _, right = np.linalg.svd(product.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4))
    a, b = left[:, 0].reshape(2, 2), right[0].reshape(2, 2)
    return tuple(m / np.sqrt(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]) for m in (a, b))


def canonical_decompose(unitary: np.ndarray) -> KAK:
    """The canonical decomposition of a 4x4 unitary matrix, with the coordinates in the Weyl chamber."""
    u = _MAGIC.conj().T @ unitary @ _MAGIC
    u = u * np.exp(-0.25j * _angle(np.linalg.det(u)))
    s = u.T @ u
    p = _diagonalize(s)
    theta = _angle(np.sum(p * (s @ p), axis=0)) / 2
    if np.cos(theta.sum()) < 0:
        theta[0] += np.pi
    a1, a2 = _factors(_MAGIC @ ((u @ p) * np.exp(-1j * theta)).real @ _MAGIC.conj().T)
    b1, b2 = _factors(_MAGIC @ p.T @ _MAGIC.conj().T)
    v = [float(c) for c in -(_SIGNS @ theta) / 4]

    # Moves between equivalent coordinates; the single-qubit gates absorb the difference.
    def shift(i, n):  # exp(-iπ/2 PP) = -i PP
        nonlocal b1, b2
        v[i] -= n * np.pi / 2
        if n % 2:
            b1, b2 = PAULIS[i] @ b1, PAULIS[i] @ b2

    def flip(i, j):  # the signs of two coordinates
        nonlocal a1, b1
        v[i], v[j] = -v[i], -v[j]
        a1, b1 = a1 @ PAULIS[3 - i - j], PAULIS[3 - i - j] @ b1

    def swap(i, j):
        nonlocal a1, a2, b1, b2
        clifford = (PAULIS[i] + PAULIS[j]) / np.sqrt(2)
        v[i], v[j] = v[j], v[i]
        a1, a2, b1, b2 = a1 @ clifford, a2 @ clifford, clifford @ b1, clifford @ b2

    for i in range(3):  # into (-π/4, π/4]
        shift(i, int(np.ceil(2 * v[i] / np.pi - 0.5 - _WALL)))
        if v[i] > np.pi / 4 - _WALL:
            v[i] = np.pi / 4
        elif abs(v[i]) < _WALL:
            v[i] = 0.0
    for i, j in ((0, 1), (0, 2), (1, 2)):
        if abs(abs(v[i]) - abs(v[j])) < _WALL:
            v[j] = float(np.copysign(v[i], v[j]))
    for i, j in ((0, 1), (1, 2), (0, 1)):
        if abs(v[i]) < abs(v[j]):
            swap(i, j)
    if v[0] < 0:
        flip(0, 1 if v[1] < 0 else 2)
    if v[1] < 0:
        flip(1, 2)
    if v[2] < 0 and v[0] == np.pi / 4:  # (x, y, z) -> (π/2 - x, y, -z)
        flip(0, 2)
        shift(0, -1)
    return KAK(a1, a2, tuple(v), b1, b2)


def _rotation(pauli: np.ndarray, angle: float) -> np.ndarray:
    return np.cos(angle / 2) * I2 - 1j * np.sin(angle / 2) * pauli


_H, _YZ, _ZX = (X + Z) / np.sqrt(2), (Y + Z) / np.sqrt(2), (Z - X) / np.sqrt(2)
_CYCLE = (I2 + 1j * (Y + Z - X)) / 2


def _canonical_layers(x: float, y: float, z: float, count: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """The single-qubit gates before, between and after ``count`` CNOTs that make ``Can(x, y, z)``."""
    if count == 0:
        return [(I2, I2)]
    if count == 1:
        return [(_H, I2), (_H @ _rotation(Z, np.pi / 2), _rotation(X, np.pi / 2))]
    if count == 2:  # CNOT (Rx(2x) ⊗ Rz(2y)) CNOT = exp(-i (x XX + y ZZ))
        return [(_YZ, _YZ), (_rotation(X, 2 * x), _rotation(Z, 2 * y)), (_YZ, _YZ)]
    return [  # Vatan and Williams; Hadamard gates turn around the first and the last CNOT of their circuit
        (_CYCLE, _ZX),
        (_H, _rotation(Y, 2 * y - np.pi / 2) @ _H),
        (_H @ _rotation(Z, 2 * z - np.pi / 2), _H @ _rotation(Y, np.pi / 2 - 2 * x)),
        (_ZX, _CYCLE.conj().T),
    ]


def _single(circuit: QuantumCircuit, matrix: np.ndarray, qubit: int) -> None:
    """Append a single-qubit unitary as a ``UGate``."""
    theta, phi, lam, phase = _EULER.angles_and_phase(matrix)
    circuit.u(theta, phi, lam, qubit)
    circuit.global_phase += phase


def synthesize_2q_to_cx(unitary: np.ndarray, most: int = 3, accuracy: float = 1e-13) -> QuantumCircuit:
    """A 4x4 unitary matrix as a circuit with as few CNOTs as possible, all controlled by qubit 0, the first tensor
    factor. Coordinates below ``accuracy`` count as zero, and so do those that ``most`` CNOTs cannot make."""
    a1, a2, (x, y, z), b1, b2 = canonical_decompose(unitary)
    excess = x, max(np.pi / 4 - x, y, abs(z)), abs(z)  # distance from the gates that take 0, 1 and 2 CNOTs
    count = min(next((k for k in range(3) if excess[k] < accuracy), 3), most)
    layers = _canonical_layers(x, y, z, count)
    layers[0] = layers[0][0] @ b1, layers[0][1] @ b2
    layers[-1] = a1 @ layers[-1][0], a2 @ layers[-1][1]
    circuit, product = QuantumCircuit(2), np.eye(4)
    for k, (first, second) in enumerate(layers):
        if k:
            circuit.cx(0, 1)
            product = product[[0, 1, 3, 2]]
        product = np.kron(first, second) @ product
        _single(circuit, first, 0), _single(circuit, second, 1)
    circuit.global_phase += np.angle(np.vdot(product, unitary))
    return circuit
