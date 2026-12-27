"""Quick checks of the fifteen-CNOT algorithm; about ten seconds."""

import sys
from pathlib import Path

import mpmath
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from su8syn import distance, fifteen, sixteen, synthesize15  # noqa: E402
from targets import NEAR_BASES, haar, near, special, structured  # noqa: E402


def cnots(circuit) -> int:
    """The number of CNOTs; checks that everything else is a named single-qubit gate."""
    assert set(circuit.count_ops()) <= {"cx", "u", "h", "rz"}
    return circuit.count_ops().get("cx", 0)


@pytest.mark.parametrize("seed", range(20))
def test_random_targets(seed):
    target = haar(np.random.default_rng(seed))
    circuit = synthesize15(target, seed=seed)
    assert cnots(circuit) == 15
    assert distance(circuit, target) < 1e-12


@pytest.mark.parametrize("name", list(special()))
def test_structured_targets(name):
    target = special()[name]
    circuit = synthesize15(target, seed=0)
    assert cnots(circuit) <= (8 if circuit.metadata["route"] == "controlled" else 15)
    assert distance(circuit, target) < 1e-12


@pytest.mark.parametrize("epsilon", [1e-1, 1e-2, 1e-3, 1e-4, 1e-13])
@pytest.mark.parametrize("base", list(NEAR_BASES))
def test_next_to_exceptional_gates(base, epsilon):
    target = near(NEAR_BASES[base], epsilon, np.random.default_rng(100))
    circuit = synthesize15(target, seed=0)
    assert cnots(circuit) <= 15
    assert distance(circuit, target) < 1e-12


def test_products_of_structured_gates():
    for seed in range(100):
        target = structured(np.random.default_rng(seed))[0]
        circuit = synthesize15(target, seed=seed)
        assert cnots(circuit) <= 15
        assert distance(circuit, target) < 1e-12


def test_fifty_digits_where_double_precision_fails():
    """At a distance of 4e-9 from a product of structured gates."""
    target = structured(np.random.default_rng([20_000, 3209]))[0]
    with pytest.raises(RuntimeError):
        synthesize15(target, seed=3209, precise=0)
    circuit = synthesize15(target, seed=3209)
    assert circuit.metadata["route"] == "Newton in 50 digits" and cnots(circuit) == 15
    assert distance(circuit, target) < 1e-12


@pytest.mark.parametrize("eigenvalues", [[1, 1j, -1, -1j], [1, 1, -1, -1], [1j, 1j, 1j, 1j]])
def test_precise_eigenvectors_are_orthogonal(eigenvalues):
    """Also for equal eigenvalues, where a general eigenvalue solver returns oblique vectors."""
    with mpmath.workdps(fifteen.DIGITS):
        frame = fifteen._precise_unitary(haar(np.random.default_rng(0), 4))
        matrix = (frame * fifteen._number(np.array(eigenvalues))).dot(fifteen._dagger(frame))
        (vectors, delta, _), gap, _ = fifteen._precise_split(matrix, False, None)
        assert abs(gap) < 1e-40
        for error in (
            vectors.dot(fifteen._dagger(vectors)) - fifteen._number(np.eye(4)),
            (vectors * delta**2).dot(fifteen._dagger(vectors)) - matrix,
        ):
            assert max(map(abs, error.ravel())) < 1e-40


def test_seven_for_paired_spectra():
    """The three factors of the block-diagonal gate if ``K0^† K1`` has a paired spectrum, and their CNOT counts."""
    pauli = np.kron(np.diag([1, -1]), np.eye(2))
    rng = np.random.default_rng(2)
    for _ in range(50):
        k0, frame = haar(rng, 4), haar(rng, 4)
        centre, u, v = rng.uniform(-np.pi, np.pi, size=3)
        k1 = k0 @ (frame * np.exp(1j * (centre + np.array([u, -u, v, -v])))) @ frame.conj().T
        (g1, g2, g3), phase = fifteen._seven(k0, k1, centre)
        assert np.allclose(g3 @ g2 @ g1, k0, atol=1e-12)
        assert np.allclose(np.exp(1j * phase) * g3 @ pauli @ g2 @ pauli @ g1, k1, atol=1e-12)
        for gate, most in ((g1, 1), (g2, 2), (g3, 2)):
            circuit = sixteen.QuantumCircuit(3)
            sixteen._pair(circuit, gate, most)
            assert cnots(circuit) <= most and distance(circuit, np.kron(np.eye(2), gate)) < 1e-12
