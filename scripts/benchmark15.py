"""The fifteen-CNOT variant of Appendix E on the targets of ``benchmark16.py``.

Writes ``results/fifteen.csv``. The defaults are those of the manuscript. About nine minutes with six processes.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from _common import RESULTS, run_all, workers
from benchmark16 import jobs
from su8syn import distance, synthesize15


def run(job: tuple) -> dict:
    kind, name, epsilon, seed, target = job
    start = time.perf_counter()
    try:
        circuit = synthesize15(target, seed=seed)
        cnots, route, error = circuit.count_ops().get("cx", 0), circuit.metadata["route"], distance(circuit, target)
    except RuntimeError:
        cnots, route, error = "", "failed", ""
    seconds = time.perf_counter() - start
    return {"kind": kind, "name": name, "epsilon": epsilon, "seed": seed, "cnots": cnots, "route": route,
            "error": error, "seconds": round(seconds, 4)}  # fmt: skip


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--haar", type=int, default=2000, help="number of Haar-random targets")
    parser.add_argument("--draws", type=int, default=200, help="targets for each base gate and distance")
    parser.add_argument("--structured", type=int, default=10_000, help="number of structured targets")
    parser.add_argument("--processes", type=int, default=workers())
    arguments = parser.parse_args()
    work = jobs(arguments.haar, arguments.draws, arguments.structured)
    rows = run_all(run, work, RESULTS / "fifteen.csv", arguments.processes)
    print("targets:", len(rows), "failed:", sum(row["route"] == "failed" for row in rows))
    print("more than 15 CNOTs:", sum(row["cnots"] != "" and row["cnots"] > 15 for row in rows))
    print("largest error:", max(row["error"] for row in rows if row["error"] != ""))
    for kind in ("haar", "special", "near", "structured"):
        seconds = [row["seconds"] for row in rows if row["kind"] == kind]
        if seconds:
            print(f"{kind}: median {np.median(seconds):.3f} s, largest {max(seconds):.1f} s")
