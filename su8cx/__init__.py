"""Exact synthesis of three-qubit unitaries with CNOTs and single-qubit gates.

``synthesize16`` is the constructive 16-CNOT algorithm; ``synthesize14`` finds the parameters of the alternating 14-CNOT
circuit numerically, and ``certify14`` proves that an exact solution is close by. ``synthesize15`` is a constructive
15-CNOT variant whose universality is tested empirically rather than proved. ``adaptive_synthesize`` searches over CNOT
patterns and fits the parameters numerically, adapting the CNOT count to the target.
"""

from .adaptive import synthesize as adaptive_synthesize
from .fifteen import synthesize as synthesize15
from .fourteen import Result
from .fourteen import certify as certify14
from .fourteen import synthesize as synthesize14
from .sixteen import circuit_matrix, distance
from .sixteen import synthesize as synthesize16

__all__ = [
    "Result",
    "adaptive_synthesize",
    "certify14",
    "circuit_matrix",
    "distance",
    "synthesize14",
    "synthesize15",
    "synthesize16",
]
