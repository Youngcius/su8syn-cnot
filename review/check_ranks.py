"""Compare modular rank witnesses against the manuscript classification, using the project's taxonomy."""
import collections
import itertools
import pathlib
import subprocess
import sys

root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "scripts"))
from taxonomy import classify, images

proved = set((root / "results/lists14.txt").read_text().split())
representatives = {}
for tail in itertools.product("xyz", repeat=13):
    w = "x" + "".join(tail)
    if any(ch * 3 in w for ch in "xyz"):
        continue
    orbit = images(w)
    if min(orbit) == w:
        representatives[w] = (classify(w, proved), len(orbit))
assert len(representatives) == 127636
result = subprocess.run([sys.argv[1]], input="\n".join(representatives)+"\n",
                        text=True, capture_output=True, check=True)
counts = collections.Counter()
totals = collections.Counter()
for w, row in zip(representatives, result.stdout.splitlines(), strict=True):
    word, rank, seed = row.split()
    assert word == w
    kind, size = representatives[w]
    key = (kind, int(rank), int(seed))
    counts[key] += 1
    totals[key] += size
print("category rank seed classes words")
for key in sorted(counts):
    print(*key, counts[key], totals[key])
assert sum(totals.values()) == 1526976
assert sum(totals[k] for k in counts if k[1] == 63) == 1504320
assert all((k[1] == 63) == (k[0] not in {"three","four"}) for k in counts)
