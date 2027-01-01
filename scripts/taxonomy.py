"""Classification of all 14-CNOT patterns into universal, excluded, and open.

A pattern is a word in the letters x, y, z for the pairs (0, 1), (1, 2), (0, 2). It is

* proved universal if a representative is in ``results/lists14.txt``, written by ``certificate/lists14.py``,
* proved not universal if it contains a parameter-deficient subword, see ``excluded``,
* open otherwise.

A repetition is two CNOTs in a row on one pair. Patterns that differ by a qubit permutation or reversal are equivalent
and form one class. ``list_ranks.py`` cross-checks the exclusions against the Jacobian rank.

Writes ``results/taxonomy.csv``: for each reason the numbers of patterns, of classes, and of patterns on a line, which
use only the pairs x and y. Takes a few seconds.
"""

from __future__ import annotations

import csv
import itertools
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELABEL = [str.maketrans("xyz", "".join(p)) for p in itertools.permutations("xyz")]

# Parameter-deficient subwords up to qubit permutation and reversal.
TRIPLE = re.compile("xxx")
THREE_DOUBLES = re.compile("xx[yz]xx[yz]xx")
FOUR_DOUBLES = re.compile("xx[yz]xx(yxyy[xz]yy|(yz|yxy|yxz)xx[yz]xx)")

EXAMPLES = {
    "distinct": "xyxyxyxyxyxyxy",  # no two in a row on one pair
    "one": "xxyxyxyxyxyxyx",  # one repetition
    "two": "xxyyxyxyxyxyxy",  # two repetitions
    "triple": "xxxyxyxyxyxyxy",  # contains TRIPLE
    "three": "xxyxxyxxyxyxyx",  # contains THREE_DOUBLES
    "four": "xxyxxyxyyxyyxy",  # contains FOUR_DOUBLES, but not THREE_DOUBLES
    "open": "xxyyxxyyxxyyxx",  # none of the above
}
GROUPS = {"Universal": ("distinct", "one", "two"), "Not universal": ("triple", "three", "four"), "Open": ("open",)}


def images(word: str) -> set[str]:
    """The lists that differ from ``word`` by a permutation of the qubits or by reversal."""
    return {w.translate(table) for table in RELABEL for w in (word, word[::-1])}


def excluded(word: str) -> str | None:
    """The parameter-deficiency exclusion rule matching ``word``, if any."""
    words = images(word)
    for name, pattern in (("triple", TRIPLE), ("three", THREE_DOUBLES), ("four", FOUR_DOUBLES)):
        if any(pattern.search(w) for w in words):
            return name
    return None


def classify(word: str, proved: set[str]) -> str:
    part = excluded(word)
    repetitions = sum(a == b for a, b in zip(word, word[1:]))
    if min(images(word)) in proved:
        assert part is None, f"{word} is proved universal and not universal"
        return ("distinct", "one", "two")[repetitions]  # no list with three or more is proved universal
    assert part or repetitions > 1, f"{word} has at most one repetition and is not proved universal"
    return part or "open"


def count() -> tuple[Counter, Counter, Counter]:
    """The numbers of lists, of classes, and of lists on a line, which use only the pairs x and y, for each row."""
    proved = set((ROOT / "results" / "lists14.txt").read_text().split())
    lists, classes, line = Counter(), Counter(), Counter()
    for word in map("".join, itertools.product("xyz", repeat=14)):
        if word[0] != "x":  # the least word of a class starts with x
            break
        same = images(word)
        if word == min(same):
            kind = classify(word, proved)
            lists[kind] += len(same)
            classes[kind] += 1
            line[kind] += sum("z" not in w for w in same)
    assert sum(lists.values()) == 3**14 and sum(line.values()) == 2**14
    for kind, example in EXAMPLES.items():
        assert classify(example, proved) == kind, example
    return lists, classes, line


if __name__ == "__main__":
    counts = count()
    for kind in EXAMPLES:
        print(f"{kind:9}", *(f"{counter[kind]:>10,}" for counter in counts))
    for status, kinds in GROUPS.items():
        print(f"{status:14}", *(f"{sum(counter[k] for k in kinds):>10,}" for counter in counts))
    path = ROOT / "results" / "taxonomy.csv"
    with open(path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("status", "reason", "example", "patterns", "classes", "line"))
        for status, kinds in GROUPS.items():
            writer.writerows((status, k, EXAMPLES[k], *(counter[k] for counter in counts)) for k in kinds)
    print("wrote", path)
