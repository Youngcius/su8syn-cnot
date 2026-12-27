"""The three-qubit modes of Tahir's compiler on the targets of ``benchmark16.py``.

The compiler is not part of this package. Get ``paper1_synthesis/compilers.py`` of github.com/heyitsshoz/Qcircuits
(the measurements used commit ac6c4fb6e9) and pass its path with ``--compilers``. The CNOT count, the matrix and the
error of every circuit are computed here. Its circuits have a fixed pattern of CNOTs, so for some targets the count
after Qiskit's transpiler at optimization level 3 is given as well.

``Exact_17_zopt`` runs on all targets except the structured products, ``Exact_17_2sided`` on them with only three draws
near each gate, and ``Mux_Exact_8`` on random gates controlled by qubit 0, where Algorithm 1 is measured too.

Writes ``results/compare_tahir.csv``. About a minute with six processes.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.linalg
from _common import RESULTS, run_all, workers
from benchmark16 import jobs
from qiskit import QuantumCircuit, transpile
from su8syn import distance, synthesize16
from targets import haar


def load(path: str):
    if "tahir_compilers" not in sys.modules:
        spec = importlib.util.spec_from_file_location("tahir_compilers", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["tahir_compilers"] = module
        spec.loader.exec_module(module)
    return sys.modules["tahir_compilers"]


def to_circuit(gates: list) -> QuantumCircuit:
    circuit = QuantumCircuit(3)
    for kind, a, b in gates:
        if kind == "CNOT":
            circuit.cx(a, b)
        else:
            circuit.unitary(b, [a])
    return circuit


def run(job: tuple) -> dict:
    kind, name, epsilon, seed, target, method, shorten, path = job
    row = {"kind": kind, "name": name, "epsilon": epsilon, "seed": seed, "method": method, "cnots": "", "error": "",
           "seconds": "", "optimized": "", "optimized_error": "", "failure": ""}  # fmt: skip
    module = None if method == "Algorithm 1" else load(path)
    start = time.perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            found = module.compile_fixed_skeleton(target, 3, method)[0] if module else synthesize16(target, seed=seed)
    except (AssertionError, RuntimeError, ValueError, np.linalg.LinAlgError) as failure:
        row["failure"] = f"{type(failure).__name__}: {failure}"
    row["seconds"] = round(time.perf_counter() - start, 4)
    if row["failure"]:
        return row
    circuit = to_circuit(found) if module else found
    row["cnots"], row["error"] = circuit.count_ops().get("cx", 0), distance(circuit, target)
    if shorten:
        short = transpile(circuit, basis_gates=["u", "cx"], optimization_level=3, seed_transpiler=0)
        row["optimized"], row["optimized_error"] = short.count_ops().get("cx", 0), distance(short, target)
    return row


def all_jobs(haar_count: int, controlled: int, draws: int, path: str) -> list[tuple]:
    out = []
    for target in jobs(haar_count, draws):
        few = target[0] != "near" or target[3] < 3
        shorten = few and (target[0] != "haar" or target[3] < 100)
        methods = ("Exact_17_zopt", "Exact_17_2sided") if few else ("Exact_17_zopt",)
        out += [(*target, method, shorten, path) for method in methods]
    for k in range(controlled):
        rng = np.random.default_rng(10_000 + k)
        target = scipy.linalg.block_diag(haar(rng, 4), haar(rng, 4))
        out += [("controlled", "", "", k, target, method, True, path) for method in ("Mux_Exact_8", "Algorithm 1")]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--compilers", type=Path, required=True, help="path of Tahir's compilers.py")
    parser.add_argument("--haar", type=int, default=2000, help="number of Haar-random targets")
    parser.add_argument("--controlled", type=int, default=200, help="number of random gates controlled by qubit 0")
    parser.add_argument("--draws", type=int, default=200, help="targets for each base gate and distance")
    parser.add_argument("--processes", type=int, default=workers())
    arguments = parser.parse_args()
    work = all_jobs(arguments.haar, arguments.controlled, arguments.draws, str(arguments.compilers.resolve()))
    rows = run_all(run, work, RESULTS / "compare_tahir.csv", arguments.processes)
    print("without a circuit:", sum(row["cnots"] == "" for row in rows), "of", len(rows))
