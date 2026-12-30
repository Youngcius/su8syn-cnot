"""Classification of all lists of fourteen CNOTs; the counts at the end of Section 3 and the table in Appendix D.

A list is a word in the letters x, y, z for the pairs (0, 1), (1, 2), (0, 2). It is

* proved universal if a representative is in ``results/lists14.txt``, written by ``certificate/lists14.py``,
* proved not universal if it contains one of the sequences of Proposition 4, see ``excluded``,
* open otherwise.

A repetition is two CNOTs in a row on one pair. Lists that differ by a permutation of the qubits or by reversal are
equivalent and form one class. Writes
``manuscript/tables/taxonomy.tex``. Takes a few seconds. ``list_ranks.py`` compares the second condition with the rank
of the derivative.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELABEL = [str.maketrans("xyz", "".join(p)) for p in itertools.permutations("xyz")]

# The sequences of Proposition 4 with one choice of the letters; the others follow by permutation and reversal.
TRIPLE = re.compile("xxx")
THREE_DOUBLES = re.compile("xx[yz]xx[yz]xx")
FOUR_DOUBLES = re.compile("xx[yz]xx(yxyy[xz]yy|(yz|yxy|yxz)xx[yz]xx)")

ROWS = {  # key: condition, example
    "distinct": (r"No two in a row on one pair, \Cref{thm:lists}", "xyxyxyxyxyxyxy"),
    "one": (r"One repetition, \Cref{cor:repetition}", "xxyxyxyxyxyxyx"),
    "two": (r"Two repetitions, by \Cref{eq:pairing}", "xxyyxyxyxyxyxy"),
    "triple": (r"\Cref{prop:excluded}(i)", "xxxyxyxyxyxyxy"),
    "three": (r"\Cref{prop:excluded}(ii)", "xxyxxyxxyxyxyx"),
    "four": (r"\Cref{prop:excluded}(iii), but not (ii)", "xxyxxyxyyxyyxy"),
    "open": ("None of the above", "xxyyxxyyxxyyxx"),
}
GROUPS = {"Universal": ("distinct", "one", "two"), "Not universal": ("triple", "three", "four"), "Open": ("open",)}


def images(word: str) -> set[str]:
    """The lists that differ from ``word`` by a permutation of the qubits or by reversal."""
    return {w.translate(table) for table in RELABEL for w in (word, word[::-1])}


def excluded(word: str) -> str | None:
    """The part of Proposition 4 that shows that the list is not universal, if there is one."""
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
    for kind, (_, example) in ROWS.items():
        assert classify(example, proved) == kind, example
    return lists, classes, line


def table(lists: Counter, classes: Counter, line: Counter) -> str:
    def row(first: str, condition: str, example: str, kinds) -> str:
        n = [sum(counter[k] for k in kinds) for counter in (lists, classes, line)]
        share = f"{100 * n[0] / 3**14:.2f}"
        numbers = f"{n[0]:,} & {share} & {n[1]:,} & {n[2]:,}".replace(",", "{,}")
        return f"{first} & {condition} & {example} & {numbers} \\\\"

    lines = [r"Status & Reason & Example & Patterns & Share (\%) & Classes & On a line \\"]
    for status, kinds in GROUPS.items():
        lines.append(r"\colrule")
        for k in kinds:
            condition, example = ROWS[k]
            lines.append(row(status if k == kinds[0] else "", condition, rf"\texttt{{{example}}}", [k]))
    lines += [r"\colrule", row("All patterns", "", "", list(ROWS))]
    body = "\n".join(lines)
    return f"\\begin{{ruledtabular}}\n\\begin{{tabular}}{{lllrrrr}}\n{body}\n\\end{{tabular}}\n\\end{{ruledtabular}}\n"


if __name__ == "__main__":
    counts = count()
    for kind in ROWS:
        print(f"{kind:9}", *(f"{counter[kind]:>10,}" for counter in counts))
    for status, kinds in GROUPS.items():
        print(f"{status:14}", *(f"{sum(counter[k] for k in kinds):>10,}" for counter in counts))
    path = ROOT / "manuscript" / "tables" / "taxonomy.tex"
    path.write_text(table(*counts))
    print("wrote", path)
