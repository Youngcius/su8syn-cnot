"""Shared set-up of the benchmark scripts: one thread per process, the package on the path, a pool, a CSV."""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import csv  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
for _path in (str(ROOT), str(ROOT / "scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 2))


def run_all(function, jobs: list, path: Path, processes: int) -> list[dict]:
    """``function`` on every job in a pool, in order of completion; the rows, sorted as the jobs, go to ``path``."""
    rows: list[dict] = []
    with ProcessPoolExecutor(processes) as pool:
        for k, row in enumerate(pool.map(function, jobs, chunksize=1)):
            rows.append(row)
            if (k + 1) % 1000 == 0 or k + 1 == len(jobs):
                print(f"{path.name}: {k + 1} of {len(jobs)}", flush=True)
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
