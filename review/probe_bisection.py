"""Repeat the single-draw experiment with and without final vector polishing.

Run from the project root. Never writes benchmark files. Both outputs use
the very same point, and the RNG order follows scripts/exceptional.py.
"""
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "scripts")]
import _common  # set up single-threaded BLAS before importing NumPy
import numpy as np
from su8cx import sixteen as s
from targets import NEAR_BASES, haar, near
from exceptional import EPSILONS

def trial(job):
    name, eps, seed, pivot = job
    rg = np.random.default_rng([400, seed])
    u = haar(rg) if eps is None else near(NEAR_BASES[name], eps, rg)
    u = s._permute(u.astype(complex), s.PIVOTS[pivot])
    rg = np.random.default_rng([500, seed, pivot])
    y, x = s._random(rg), s._random(rg)
    root_det = np.sqrt(np.linalg.det(u) + 0j)
    here, there = [s._points(u, frame, root_det) for frame in (y, s._orthogonal(y))]
    # The orthogonal partner minimizes the magnitude of the inner product.
    match = [int(np.argmin([abs(np.vdot(a.fx[:,0], b.fx[:,0])) for b in there])) for a in here]
    ok = len(set(match)) == 4 and all(s._index(a)+s._index(there[j]) == 3 for a,j in zip(here,match))
    point = s._bisection(u, y, np.array([x, s._orthogonal(x)]).T)
    if point is None:
        return name, eps, ok, False, False, True
    raw = s.distance(s._circuit(point), u)
    polished = s.distance(s._circuit(s._polish(point)), u)
    return name, eps, ok, raw < 1e-10, polished < 1e-10, False

if __name__ == "__main__":
    jobs = [("Haar", None, k, p) for k in range(1000) for p in range(3)]
    jobs += [(name, eps, k, p) for name in NEAR_BASES for eps in EPSILONS for k in range(100) for p in range(3)]
    counts = {}
    with ProcessPoolExecutor(4) as pool:
        for name,eps,ok,raw,polished,missing in pool.map(trial,jobs,chunksize=20):
            for key in [(name,eps), ("Total",None)]:
                counts.setdefault(key,Counter()).update(n=1,matched=int(ok),raw=int(raw),
                                                       polished=int(polished),missing=int(missing))
    print("target epsilon n matched raw polished missing")
    for key,c in counts.items():
        print(*key, *(c[k] for k in ("n","matched","raw","polished","missing")))
