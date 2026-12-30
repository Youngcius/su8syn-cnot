# Three-Qubit Unitary Synthesis with CNOT gates

[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://www.python.org) [![License](https://img.shields.io/badge/license-MIT-green)](./LICENSE)

Code for the paper *On the Problem of Three-Qubit Unitary Synthesis with CNOT Gates*. <!-- TODO: link to arXiv -->

Exact synthesis of a three-qubit unitary takes 14 CNOTs in the worst case, as proved by [Dong and Fan](https://doi.org/10.5281/zenodo.25332391). This repository contains

- a **constructive algorithm** that synthesizes any three-qubit unitary with at most 16 CNOTs, without fitting circuit angles, and
- **computer-checked certificates** for which patterns of 14 CNOTs are universal, i.e., reach every three-qubit unitary.


## Installation

```bash
git clone https://github.com/Youngcius/su8syn-cnot.git
cd su8syn-cnot
pip install -r requirements.txt
```


## Usage

```python
from scipy.stats import unitary_group
from su8cx import distance, synthesize16

target = unitary_group.rvs(8)
circuit = synthesize16(target)      # a Qiskit QuantumCircuit

circuit.count_ops()["cx"]           # 16
distance(circuit, target)           # largest entry error, up to a global phase
```

| Function | CNOTs | Method |
| --- | --- | --- |
| `synthesize16` | at most 16 | Constructive, the main algorithm of the paper; fewer CNOTs for structured gates, e.g., 6 for Toffoli |
| `synthesize15` | at most 15 | Constructive variant; whether it covers every unitary is open |
| `synthesize14` | 14 | Numerical fit of the angles on a universal pattern; `certify14` proves that an exact solution is nearby |
| `adaptive_synthesize` | varies | Numerical search over CNOT placements, optionally restricted by a `coupling_map` |

Matrices are big-endian, i.e., qubit 0 is the first tensor factor. Reverse the qubits of a matrix that comes from Qiskit:

```python
from qiskit.circuit.library import CCXGate
from qiskit.quantum_info import Operator

circuit = synthesize16(Operator(CCXGate()).reverse_qargs().data)
Operator(circuit).equiv(CCXGate())  # True
```


## Reproducing the results

```bash
# Certificates
python certificate/verify14.py          # the alternating pattern is universal
python certificate/nonrepeating14.py    # so is every pattern without two CNOTs in a row on one pair
python certificate/lists14.py           # universality test for patterns with repeated pairs
python scripts/taxonomy.py              # all 3^14 patterns: universal, not universal, or open

# Benchmarks, written to results/
python scripts/benchmark16.py           # likewise benchmark15.py, benchmark14.py, benchmark_adaptive.py
python scripts/compare_tahir.py --compilers PATH    # comparison with github.com/heyitsshoz/Qcircuits

# Tables and figures of the paper
python scripts/tables.py
python scripts/figures.py
```

See the docstring of each script for details.


## Citation

```bibtex
@article{yang2026three,
  title={On the Problem of Three-Qubit Unitary Synthesis with CNOT Gates},
  author={Yang, Zhaohui and Zhang, Ruiyun and Liu, Yingjian and Xie, Yuan},
  year={2026}
}
```


## License

This project is licensed under the MIT License -- see the [LICENSE](LICENSE) file for details.
