"""The targets of the benchmarks and tests: 8x8 unitaries with qubit 0 as the first tensor factor."""

from __future__ import annotations

import numpy as np
import scipy.linalg
from qiskit import QuantumCircuit
from qiskit.circuit.library import CCXGate, CCZGate, CSwapGate, QFTGate, RCCXGate
from qiskit.quantum_info import Operator


def matrix(gate) -> np.ndarray:
    """The matrix of a Qiskit gate or circuit on three qubits, qubit 0 first."""
    return Operator(gate).reverse_qargs().data


def haar(rng: np.random.Generator, n: int = 8) -> np.ndarray:
    """A Haar-random unitary."""
    gauss = rng.normal(size=(2, n, n))
    q, r = np.linalg.qr(gauss[0] + 1j * gauss[1])
    return q * (np.diag(r) / np.abs(np.diag(r)))


def near(base: np.ndarray, epsilon: float, rng: np.random.Generator) -> np.ndarray:
    """``exp(i epsilon H) base`` for a random Hermitian ``H`` of operator norm 1."""
    gauss = rng.normal(size=(2, 8, 8))
    h = gauss[0] + 1j * gauss[1]
    h = h + h.conj().T
    return scipy.linalg.expm(1j * epsilon * h / np.linalg.norm(h, 2)) @ base


def _on(gate: np.ndarray, qubits: list[int]) -> np.ndarray:
    circuit = QuantumCircuit(3)
    circuit.unitary(gate, qubits[::-1])  # a matrix with the first factor on qubits[0]
    return matrix(circuit)


NEAR_BASES = {"identity": np.eye(8), "Toffoli": matrix(CCXGate()), "Fredkin": matrix(CSwapGate())}


def structured(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """A product of up to four structured gates on random qubits, with identities, Clifford gates, random gates or Pauli
    rotations on single qubits between them, then moved a distance ``ε`` in a random direction, often also a structured
    one. Here ``ε`` is log-uniform between 10^-14.5 and 10^-0.5, or zero in one case of seven. Returns ``ε`` too."""
    paulis = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    strings = [np.kron(np.kron(p, q), r) for p in paulis for q in paulis for r in paulis][1:]
    clifford = [np.array([[1, 1], [1, -1]]) / np.sqrt(2), np.diag([1, 1j])]
    kind = rng.integers(4)

    def single():
        gate = np.eye(2)
        if kind == 1:
            for _ in range(rng.integers(5)):
                gate = clifford[rng.integers(2)] @ gate
        return [gate, gate, haar(rng, 2), scipy.linalg.expm(1j * rng.normal() * paulis[rng.integers(1, 4)])][kind]

    def local():
        return np.kron(np.kron(single(), single()), single())

    def gate():
        pair, order = [int(q) for q in rng.permutation(3)[:2]], rng.permutation(3)
        choice = rng.integers(7)
        if choice == 0:
            return _on(np.eye(4)[[0, 1, 3, 2]], pair)  # CNOT
        if choice == 1:
            return _on(np.eye(4)[[0, 2, 1, 3]], pair)  # SWAP
        if choice == 2:
            return _on(haar(rng, 4), pair)
        if choice in (3, 4):
            base = NEAR_BASES["Toffoli" if choice == 3 else "Fredkin"]
            return base.reshape([2] * 6).transpose([*order, *(order + 3)]).reshape(8, 8)
        if choice == 5:
            return np.diag(np.exp(1j * np.pi * rng.integers(0, 8, 8) / 4))
        return scipy.linalg.expm(1j * rng.normal() * strings[rng.integers(63)])

    unitary = local()
    for _ in range(rng.integers(5)):
        unitary = local() @ gate() @ unitary
    epsilon = 10 ** rng.uniform(-14.5, -0.5) if rng.random() > 1 / 7 else 0.0
    direction = rng.integers(4)
    if direction == 0:
        gauss = rng.normal(size=(2, 8, 8))
        h = gauss[0] + 1j * gauss[1]
        h = h + h.conj().T
    elif direction == 1:
        h = strings[rng.integers(63)]
    elif direction == 2:
        h = sum(rng.normal() * strings[k] for k in rng.choice(63, rng.integers(2, 6)))
    else:
        h = np.diag(rng.normal(size=8))
    return scipy.linalg.expm(1j * epsilon * h / np.linalg.norm(h, 2)) @ unitary, epsilon


def special(seed: int = 0) -> dict[str, np.ndarray]:
    """Structured targets: the usual three-qubit gates, gates of fewer qubits, and random members of subgroups."""
    rng = np.random.default_rng(seed)
    toffoli = matrix(CCXGate())
    swap = np.eye(4)[[0, 2, 1, 3]]
    shift = QuantumCircuit(3)
    shift.swap(0, 1), shift.swap(1, 2)
    controlled = scipy.linalg.block_diag(haar(rng, 4), haar(rng, 4))
    orthogonal = scipy.linalg.expm((lambda a: a - a.T)(rng.normal(size=(8, 8))))
    targets = {
        "identity": np.eye(8),
        "Toffoli": toffoli,
        "CCZ": matrix(CCZGate()),
        "Fredkin": matrix(CSwapGate()),
        "Margolus": matrix(RCCXGate()),
        "SWAP of qubits 0 and 2": _on(swap, [0, 2]),
        "cyclic shift of the qubits": matrix(shift),
        "QFT": matrix(QFTGate(3)),
        "random local gate": np.kron(np.kron(haar(rng, 2), haar(rng, 2)), haar(rng, 2)),
        "random gate on qubits 0, 1": _on(haar(rng, 4), [0, 1]),
        "random gate on qubits 0, 2": _on(haar(rng, 4), [0, 2]),
        "random gate controlled by qubit 0": controlled,
        "Toffoli between random local gates": (
            np.kron(np.kron(haar(rng, 2), haar(rng, 2)), haar(rng, 2))
            @ toffoli
            @ np.kron(np.kron(haar(rng, 2), haar(rng, 2)), haar(rng, 2))
        ),
        "Toffoli times a random gate on qubits 1, 2": _on(haar(rng, 4), [1, 2]) @ toffoli,
        "random diagonal": np.diag(np.exp(2j * np.pi * rng.random(8))),
        "random real orthogonal": orthogonal,
    }
    for k in range(2):
        targets[f"random permutation {k + 1}"] = np.eye(8)[rng.permutation(8)]
    targets["block-diagonal permutation"] = np.eye(8)[[1, 0, 2, 3, 6, 7, 4, 5]]
    return targets
