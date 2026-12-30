"""Quick checks of the certificate, of both algorithms and of the propositions; about half a minute."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "certificate"), str(ROOT / "scripts")]

import nonrepeating14  # noqa: E402
from su8cx import (  # noqa: E402
    adaptive_synthesize,
    certify14,
    circuit_matrix,
    distance,
    fourteen,
    sixteen,
    synthesize14,
    synthesize15,
    synthesize16,
)
from targets import NEAR_BASES, haar, near, special, structured  # noqa: E402
from verify14 import certificate  # noqa: E402


def cnots(circuit) -> int:
    """The number of CNOTs; checks that everything else is a named single-qubit gate."""
    assert set(circuit.count_ops()) <= {"cx", "u", "h", "rx", "ry", "rz"}
    return circuit.count_ops().get("cx", 0)


def test_degree_is_one():
    assert certificate() == (17, 54, 1)


def test_lists_without_consecutive_repetitions_are_universal():
    assert (nonrepeating14.lists, nonrepeating14.proved) == (4096, 4096)


@pytest.mark.parametrize("seed", range(10))
def test_sixteen_on_random_targets(seed):
    target = haar(np.random.default_rng(seed))
    circuit = synthesize16(target, seed=seed)
    assert cnots(circuit) == 16
    assert distance(circuit, target) < 1e-10


@pytest.mark.parametrize("name", list(special()))
def test_sixteen_on_structured_targets(name):
    target = special()[name]
    circuit = synthesize16(target, seed=0)
    assert cnots(circuit) <= (8 if circuit.metadata["route"] == "controlled" else 16)
    assert distance(circuit, target) < 1e-10


@pytest.mark.parametrize(
    "name, most",
    [("Toffoli", 6), ("CCZ", 6), ("random diagonal", 6), ("Fredkin", 8), ("random gate controlled by qubit 0", 8)],
)
def test_controlled_gates_take_eight_at_most(name, most):
    circuit = synthesize16(special()[name], seed=0)
    assert circuit.metadata["route"] == "controlled" and cnots(circuit) <= most


@pytest.mark.parametrize(
    "name, most",
    [("identity", 0), ("random local gate", 0), ("SWAP of qubits 0 and 2", 3), ("random gate on qubits 0, 1", 3)],
)
def test_gates_of_fewer_qubits(name, most):
    assert cnots(synthesize16(special()[name], seed=0)) <= most


@pytest.mark.parametrize("epsilon", [10.0**-k for k in range(1, 15)])
@pytest.mark.parametrize("base", list(NEAR_BASES))
def test_sixteen_next_to_exceptional_gates(base, epsilon):
    target = near(NEAR_BASES[base], epsilon, np.random.default_rng(100))
    circuit = synthesize16(target, seed=0)
    assert cnots(circuit) <= 16
    assert distance(circuit, target) < 1e-10


def test_sixteen_on_products_of_structured_gates():
    for seed in range(100):
        target = structured(np.random.default_rng(seed))[0]
        circuit = synthesize16(target, seed=seed)
        assert cnots(circuit) <= 16
        assert distance(circuit, target) < 1e-10


def test_sixteen_when_linear_algebra_does_not_converge(monkeypatch):
    """LAPACK's cosine-sine decomposition fails for some frames of the first target; the search goes on with others."""
    target = structured(np.random.default_rng([777_000, 2919]))[0]
    for seed in range(20):
        circuit = synthesize16(target, seed=seed)
        assert cnots(circuit) <= 16 and distance(circuit, target) < 1e-10

    def fail(*args):
        raise np.linalg.LinAlgError

    monkeypatch.setattr(sixteen, "_newton", fail)
    target = haar(np.random.default_rng(0))
    circuit = synthesize16(target, seed=0)
    assert circuit.metadata["route"] == "bisection" and cnots(circuit) == 16
    assert distance(circuit, target) < 1e-10


def _curve_cases():
    for seed in range(5):
        yield haar(np.random.default_rng(seed))
        for base in NEAR_BASES.values():
            for epsilon in (1e-2, 1e-5, 1e-8):
                yield near(base, epsilon, np.random.default_rng(seed)).astype(complex)


def test_index_above_orthogonal_rows():
    """The step ``N -> 3 - N`` in the proof of Theorem 1, and the identity of the two cubics behind it."""
    rng = np.random.default_rng(0)
    for target in _curve_cases():
        y, root = sixteen._random(rng), np.sqrt(np.linalg.det(target))
        here, there = (sixteen._points(target, row, root) for row in (y, sixteen._orthogonal(y)))
        assert sorted(map(sixteen._index, here)) == sorted(3 - sixteen._index(point) for point in there)
    point = here[0]
    other = sixteen._point(target, sixteen._orthogonal(point.fx[:, 0]), sixteen._orthogonal(y), root)
    inside, outside = (np.sort(np.abs(np.roots(sixteen._cubic(p)))) for p in (point, other))
    assert np.allclose(inside, 1 / outside[::-1], rtol=1e-5)


def test_one_bisection_is_enough():
    """From any ``y`` the bisection finds frames that pass both tests, with no Newton's method and no second draw."""
    rng = np.random.default_rng(1)
    for target in _curve_cases():
        x = sixteen._random(rng)
        point = sixteen._bisection(target, sixteen._random(rng), np.array([x, sixteen._orthogonal(x)]).T)
        point = sixteen._polish(point)
        circuit = sixteen._circuit(point)
        assert point.cos.min() < 1e-9 and cnots(circuit) <= 16
        assert distance(circuit, target) < 1e-9


def test_eight_for_block_diagonal_gates():
    """Proposition 1: the four factors, and their CNOT counts."""
    pauli = np.kron(np.diag([1, -1]), np.eye(2))
    rng = np.random.default_rng(2)
    for _ in range(20):
        k0, k1 = haar(rng, 4), haar(rng, 4)
        (g0, g1, g2, g3), phase = sixteen._multiplexor(k0, k1)
        assert np.allclose(g3 @ g2 @ g1 @ g0, k0, atol=1e-13)
        assert np.allclose(np.exp(1j * phase) * g3 @ pauli @ g2 @ pauli @ g1 @ pauli @ g0, k1, atol=1e-13)
        for gate, most in ((g0, 0), (g1, 1), (g2, 2), (g3, 2)):
            circuit = sixteen.QuantumCircuit(3)
            sixteen._pair(circuit, gate, most)
            assert cnots(circuit) <= most and distance(circuit, np.kron(np.eye(2), gate)) < 1e-13


@pytest.mark.parametrize("synthesize", [adaptive_synthesize, synthesize14, synthesize15, synthesize16])
@pytest.mark.parametrize("target", [2 * np.eye(8), np.eye(4), np.ones((8, 8)), np.full((8, 8), np.nan)])
def test_targets_must_be_unitary(synthesize, target):
    with pytest.raises(ValueError, match="not a unitary"):
        synthesize(target)


def test_fourteen_accuracy_and_starts():
    target = haar(np.random.default_rng(0))
    for accuracy in (1e-3, 1e-6, 1e-13):
        assert synthesize14(target, seed=0, accuracy=accuracy).error < 3 * accuracy
    with pytest.raises(ValueError, match="double precision"):
        synthesize14(target, accuracy=1e-16)
    hard = near(NEAR_BASES["identity"], 1e-3, np.random.default_rng(200))
    with pytest.raises(RuntimeError, match="1 random starts"):
        synthesize14(hard, seed=0, max_starts=1)


def test_fourteen_keeps_the_sign_of_rough_solutions():
    """Angles that are only good to 1e-5 are recognized as a solution for ``V`` or for ``-V``."""
    result = synthesize14(haar(np.random.default_rng(0)), seed=0)
    rough = result.angles + 3e-6 * np.random.default_rng(1).normal(size=65)
    lift = fourteen.matrix(np.remainder(rough + np.pi, 2 * np.pi) - np.pi)
    lift = result.unitary * np.sign(np.vdot(lift, result.unitary).real)
    assert fourteen._same(rough, lift) and not fourteen._same(rough, -lift)


@pytest.mark.parametrize("seed", range(3))
def test_fourteen_with_certificate(seed):
    target = haar(np.random.default_rng(seed))
    result = synthesize14(target, seed=seed)
    circuit = result.circuit()
    assert cnots(circuit) == 14
    assert distance(circuit, target) < 1e-11
    radius, angles = certify14(result)
    assert radius < 1e-9 and len(angles) == 65


def test_no_regular_frames_for_the_kind_of_toffoli():
    """Proposition 5 on random frames, where ``A`` and ``B`` are invertible: the phase defects are never both small."""
    target = np.diag([1, 1, 1, -1, 1, 1, 1, 1]).astype(complex)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        point = sixteen._point(target, sixteen._random(rng), sixteen._random(rng), 1j)
        diagonals = np.diag(point.v), np.diag(point.w)
        assert max(abs(np.angle(d[3] / d[0])) for d in diagonals) > np.pi / 2 - 1e-6


@pytest.mark.parametrize(
    ("name", "most"), [("identity", 0), ("random gate on qubits 0, 2", 3), ("Margolus", 4), ("Toffoli", 6), ("QFT", 7)]
)
def test_adaptive_search(name, most):
    target = special(0)[name]
    circuit = adaptive_synthesize(target, seed=0)
    assert set(circuit.count_ops()) <= {"cx", "u"} and cnots(circuit) <= most
    assert np.abs(circuit_matrix(circuit) - target).max() < 1e-12  # the global phase as well


def test_adaptive_search_on_a_line():
    circuit = adaptive_synthesize(special(0)["Toffoli"], seed=0, coupling_map=[(1, 0), (1, 2)])
    pairs = {tuple(sorted(circuit.find_bit(q).index for q in i.qubits)) for i in circuit.data if len(i.qubits) == 2}
    assert pairs == {(0, 1), (1, 2)} and distance(circuit, special(0)["Toffoli"]) < 1e-12
    with pytest.raises(ValueError, match="expected pairs"):
        adaptive_synthesize(np.eye(8), coupling_map=[(0, 3)])
    with pytest.raises(RuntimeError, match="at most 2 CNOTs"):
        adaptive_synthesize(special(0)["Toffoli"], max_cnots=2)
