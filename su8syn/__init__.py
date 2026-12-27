"""Exact synthesis of three-qubit unitaries with CNOTs and single-qubit gates.

``synthesize16`` is the constructive algorithm of Section II of the manuscript; ``synthesize14`` finds the angles of
the fourteen-CNOT circuit of Theorem 2 numerically, and ``certify14`` proves that an exact solution is close by.
``synthesize15`` is constructive as well and saves one CNOT over ``synthesize16``, but that it succeeds for every target
is tested, not proved.
"""

from .fifteen import synthesize as synthesize15
from .fourteen import Result
from .fourteen import certify as certify14
from .fourteen import synthesize as synthesize14
from .sixteen import circuit_matrix, distance
from .sixteen import synthesize as synthesize16

__all__ = ["Result", "certify14", "circuit_matrix", "distance", "synthesize14", "synthesize15", "synthesize16"]
