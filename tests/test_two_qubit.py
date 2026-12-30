"""The canonical decomposition and the circuits of at most three CNOTs."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from qiskit.quantum_info import Operator  # noqa: E402
from su8cx.two_qubit import canonical_decompose, canonical_gate, synthesize_2q_to_cx  # noqa: E402
from targets import haar  # noqa: E402

QUARTER = np.pi / 4
# Weyl coordinates and the number of CNOTs that they take
CASES = [
    ((0, 0, 0), 0),
    ((QUARTER, 0, 0), 1),
    ((0.3, 0, 0), 2),
    ((QUARTER, QUARTER, 0), 2),
    ((0.6, 0.6, 0), 2),
    ((0.6, 0.3, 1e-9), 3),
    ((0.6, 0.3, -0.3), 3),
    ((QUARTER, 0.4, 0.2), 3),
    ((QUARTER, QUARTER, QUARTER), 3),
]


def _locals(rng) -> np.ndarray:
    return np.exp(1j * rng.uniform(0, 2 * np.pi)) * np.kron(haar(rng, 2), haar(rng, 2))


def _error(circuit, unitary) -> float:
    return np.abs(Operator(circuit.reverse_bits()).data - unitary).max()  # with the global phase


@pytest.mark.parametrize(("coordinates", "cnots"), CASES)
def test_coordinates_and_cnots(coordinates, cnots):
    rng = np.random.default_rng(0)
    for _ in range(5):
        unitary = _locals(rng) @ canonical_gate(*coordinates) @ _locals(rng)
        assert np.allclose(canonical_decompose(unitary).coordinates, coordinates, rtol=0, atol=1e-14)
        circuit = synthesize_2q_to_cx(unitary)
        assert circuit.count_ops().get("cx", 0) == cnots
        assert _error(circuit, unitary) < 1e-13


def test_random_gates_and_their_factors():
    rng = np.random.default_rng(1)
    for _ in range(50):
        unitary = haar(rng, 4)
        a1, a2, (x, y, z), b1, b2 = canonical_decompose(unitary)
        assert np.pi / 4 >= x >= y >= abs(z)
        product = np.kron(a1, a2) @ canonical_gate(x, y, z) @ np.kron(b1, b2)
        assert abs(abs(np.vdot(product, unitary)) - 4) < 1e-13
        circuit = synthesize_2q_to_cx(unitary)
        assert circuit.count_ops()["cx"] == 3 and _error(circuit, unitary) < 1e-13


def test_fewer_cnots_than_the_gate_takes():
    """With a limit, the coordinate that the CNOTs cannot make is dropped, and nothing else."""
    unitary = canonical_gate(0.6, 0.3, 1e-6)
    circuit = synthesize_2q_to_cx(unitary, most=2)
    assert circuit.count_ops()["cx"] == 2 and _error(circuit, unitary) < 1.1e-6
