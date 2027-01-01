# Three-Qubit Unitary Synthesis with CNOT Gates

[![Python](https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=FFD43B)](https://www.python.org) [![License](https://img.shields.io/badge/license-MIT-green?logo=opensourceinitiative&logoColor=white&color=3DA639)](./LICENSE)  [![arXiv](https://img.shields.io/badge/arXiv-2612.49110-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.49110)



Code and data for the paper *[On the Problem of Three-Qubit Unitary Synthesis with CNOT Gates](https://arxiv.org/abs/2612.49110)*.

This repository mainly contains

- a **constructive algorithm** that synthesizes any three-qubit unitary with at most 16 CNOTs, without fitting circuit parameters, and
- **computer-checked certificates** for which patterns of 14 CNOTs are universal, i.e., reach every three-qubit unitary.


## Usage

```python
from scipy.stats import unitary_group
from su8cx import distance, synthesize16

target = unitary_group.rvs(8)
circuit = synthesize16(target)      # a Qiskit QuantumCircuit instance

circuit.count_ops()["cx"]           # 16
distance(circuit, target)           # largest entry error, up to a global phase
```

| Function | CNOTs | Method |
| --- | --- | --- |
| `synthesize16` | at most 16 | Constructive, the main algorithm of the paper; fewer CNOTs for structured gates, e.g., 6 for Toffoli |
| `synthesize15` | at most 15 | Constructive variant; whether it covers every unitary is open |
| `synthesize14` | 14 | Numerical fit of the parameters on a universal pattern; `certify14` proves that an exact solution is nearby |
| `adaptive_synthesize` | varies | Search-based synthesis (approximate synthesis), searching over CNOT placements and optimizing parameters, optionally restricted by a `coupling_map` |

Matrices are big-endian, i.e., qubit 0 is the first tensor factor. Reverse the qubits of a matrix that comes from Qiskit:

```python
from qiskit.circuit.library import CCXGate
from qiskit.quantum_info import Operator

circuit = synthesize16(Operator(CCXGate()).reverse_qargs().data)
Operator(circuit).equiv(CCXGate())  # True
circuit.draw('mpl')
```

![](results/ccx.svg)

To compare Algorithm 1, the search-based synthesis and [Qcircuits](https://github.com/heyitsshoz/Qcircuits) on a target and seed of your choice, open the interactive page:

```bash
python demo/explorer.py --compilers Qcircuits/paper1_synthesis/compilers.py    # without the option: no Qcircuits
```



## Key Results

### 16-CNOT constructive synthesis

| Target | CNOTs |
| :--- | ---: |
| Random U(8) | 16 |
| Identity | 0 |
| Toffoli | 6 |
| CCZ | 6 |
| Fredkin | 8 |
| Margolus | 8 |
| SWAP<sub>a,c</sub> | 3 |
| Random U(2)<sup>⊗3</sup> | 0 |
| Random U(4)<sub>a,b</sub> | 3 |
| Random diag(U(4), U(4)) | 8 |
| U(2)<sup>⊗3</sup> · CCX · U(2)<sup>⊗3</sup> | 8 |
| U(4)<sub>b,c</sub> · CCX<sub>a,b,c</sub> | 8 |
| Random diagonal | 6 |
| Random SO(8) | 16 |
| Random permutation | 16 |
| Block-diagonal permutation | 5 |

### Universality and Classification of 14-CNOT patterns

![Classification of all 3^14 = 4,782,969 patterns of 14 CNOTs](results/taxonomy.svg)


## Reproducing the results

```bash
# Certificates
python certificate/verify14.py          # the alternating pattern is universal
python certificate/nonrepeating14.py    # so is every pattern without two CNOTs in a row on one pair
python certificate/lists14.py           # universality test for patterns with repeated pairs (--check also verifies that all pairings are 0 or 1)
python scripts/taxonomy.py              # all 3^14 patterns: universal, not universal, or open

# Benchmarks, written to results/
python scripts/benchmark16.py           # likewise benchmark15.py, benchmark14.py, benchmark_adaptive.py
python scripts/compare_tahir.py --compilers PATH    # comparison with github.com/heyitsshoz/Qcircuits
```

See the docstring of each script for details.


## Citation

```bibtex
@article{yang2026problem,
  title={On the Problem of Three-Qubit Unitary Synthesis with {CNOT} Gates},
  author={Yang, Zhaohui and Zhang, Ruiyun and Liu, Yingjian and Xie, Yuan},
  journal={arXiv preprint arXiv:2612.49110},
  year={2026}
}
```


## License

This project is licensed under the MIT License -- see the [LICENSE](LICENSE) file for details.
