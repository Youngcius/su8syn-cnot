# Three-qubit unitaries with fourteen and sixteen CNOTs

This directory holds the manuscript *Constructive synthesis of three-qubit unitaries with sixteen CNOTs and universality of
fourteen-CNOT circuits* and everything needed to check it. Nothing here depends on the rest of the repository.

| Result | Status | Where |
| --- | --- | --- |
| Every three-qubit unitary has a circuit with 16 CNOTs that comes from a point on a curve of frames of one qubit, where an integer jumps | proved for every unitary; the reduction to two conditions on the frames is due to Yu and Qian (OpenRSI Physics Commons, issue 3670) | Theorem 1 |
| Bisection of this integer finds the circuit, and no circuit angles are fitted | proved for almost every unitary in exact arithmetic; rounding errors are tested, not bounded, and every circuit is checked | Proposition 2, Algorithm 1, `su8syn/sixteen.py` |
| Gates that are block diagonal in a frame of one qubit (Toffoli, Fredkin, ...) take at most 8 CNOTs | proved, closed form | Proposition 1 |
| Next to gates of Toffoli's kind, generic frames give no solution, so the curve is needed | proved | Proposition 4 |
| A variant with 15 CNOTs that solves three conditions on the frames | constructive and tested; that a solution always exists is an open problem | Appendix E, `su8syn/fifteen.py` |
| Every three-qubit unitary has a circuit with 14 CNOTs, on the alternating pattern `(bc, ab)^7` and on the cyclic pattern `(bc, ab, ac)^4 (bc, ab)` | first proved by Dong and Fan (doi:10.5281/zenodo.25332391) for both patterns; here a second proof, with a 55-line certificate for the alternating one and through Theorem 3 for the cyclic one | Theorem 2, `certificate/verify14.py`, `certificate/nonrepeating14.py` |
| The same holds for every list of 14 CNOTs without two in a row on one pair (24,576 lists) | proved, with a finite exact computation | Theorem 3, `certificate/nonrepeating14.py` |
| Angles for the 14-CNOT circuit | numerical fit of 65 angles on the fixed pattern; a contraction argument then proves an exact solution nearby | Section IV, `su8syn/fourteen.py` |

## Use

```bash
pip install -r requirements.txt     # Python 3.10 or newer
```

```python
import numpy as np
from scipy.stats import unitary_group
from su8syn import certify14, distance, synthesize14, synthesize16

target = unitary_group.rvs(8, random_state=1)

circuit = synthesize16(target, seed=0)          # a Qiskit circuit of cx, u, rz and h; qubit 0 is the first factor
circuit.count_ops()["cx"], circuit.metadata     # 16, {'route': 'Newton'}
distance(circuit, target)                       # largest entry error, up to a global phase

result = synthesize14(target, seed=0)           # angles of the 14-CNOT circuit
result.circuit()
radius, angles = certify14(result)              # an exact solution lies within `radius` of `angles`
```

**Qubit order.** The matrices use the order of the manuscript, in which qubit 0 is the first tensor factor (big-endian).
Qiskit's `Operator(circuit)` and `gate.to_matrix()` use the opposite order (little-endian). Reverse a matrix from Qiskit
before the synthesis, and compare with `su8syn.circuit_matrix(circuit)`:

```python
from qiskit.circuit.library import CCXGate
from qiskit.quantum_info import Operator

toffoli = Operator(CCXGate()).reverse_qargs().data      # not CCXGate().to_matrix()
circuit = synthesize16(toffoli)                         # 6 CNOTs
Operator(circuit).equiv(CCXGate())                      # True
```

## Reproduce

Run these in this directory. The times are for an Apple M3 Max.

| Command | Result | Time |
| --- | --- | --- |
| `python certificate/verify14.py` | the degree computation of Theorem 2 for the alternating pattern, `Euler, sum, degree = (17, 54, 1)`; needs Python only | 1 s |
| `python certificate/nonrepeating14.py` | Theorem 3, `13440 states, 4096 of 4096 lists`; needs NumPy | 15 s |
| `python certificate/crosscheck14.py` | the second computation of Appendix D; needs NumPy | 45 s |
| `python certificate/crosscheck_lists.py` | compares the two programs for 13 lists | 5 min, 6 processes |
| `python certificate/lists14.py` | all lists without three in a row on one pair, `results/lists14.txt` | 3 min, 8 processes |
| `python scripts/list_ranks.py` | ranks of the derivatives of these lists, the counts at the end of Section III | 30 s, 6 processes |
| `python -m pytest tests` | a short test suite | 30 s |
| `python scripts/benchmark16.py` | `results/sixteen.csv` | 2 min, 6 processes |
| `python scripts/benchmark15.py` | `results/fifteen.csv`, the tests in Appendix E | 9 min, 6 processes |
| `python scripts/benchmark14.py` | `results/fourteen.csv` | 4.5 min, 6 processes |
| `python scripts/exceptional.py` | `results/exceptional.csv`, the test of the bisection alone in Section V | 1.5 min, 8 processes |
| `python scripts/compare_tahir.py --compilers PATH` | `results/compare_tahir.csv`, the comparison in Section V; `PATH` is `paper1_synthesis/compilers.py` of https://github.com/heyitsshoz/Qcircuits at commit ac6c4fb6e9, which is not included here | 1 min, 6 processes |
| `python scripts/tables.py` | `manuscript/tables/*.tex` | 2 s |
| `python scripts/figures.py` | `manuscript/figures/*.pdf` | 5 s |
| `cd manuscript && latexmk -pdf main.tex` | `manuscript/main.pdf` | 15 s |

`benchmark16.py` and `benchmark14.py` take `--haar N` for fewer random targets and `--processes N`. They overwrite the
files in `results/`, from which the tables and the figure of the running times are made. Seeds are fixed, but the times change.

## Manuscript

`manuscript/main.tex` uses REVTeX 4.2 with the Physical Review layout (`aps,pra,twocolumn`). For Physical Review
Research, replace `pra` by `prresearch` with a REVTeX version that has this option; 4.2f does not. The circuits are
quantikz sources in `manuscript/circuits/`, one file each. The listing in Appendix B is read from
`certificate/verify14.py`, so the printed program is the one that runs.
