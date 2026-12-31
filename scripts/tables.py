"""The tables of the manuscript, from ``results/*.csv``, as LaTeX in ``manuscript/tables``.

They are in the style of RevTeX: ``ruledtabular`` draws the double rules at the top and bottom, ``\\colrule`` the
single ones, and the short rules under the group headings are ``\\cmidrule`` of booktabs.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "manuscript" / "tables"
ROUTES = {"controlled": "C", "Newton": "N", "bisection": "B"}
SPECIAL_LABELS = {
    "identity": "Identity",
    "Toffoli": "Toffoli",
    "CCZ": "CCZ",
    "Fredkin": "Fredkin",
    "Margolus": "Margolus",
    "SWAP of qubits 0 and 2": r"$\mathrm{SWAP}_{a,c}$",
    "cyclic shift of the qubits": "Cyclic shift",
    "QFT": "QFT",
    "random local gate": r"Random $\U(2)^{\otimes 3}$",
    "random gate on qubits 0, 1": r"Random $\U(4)_{a,b}$",
    "random gate on qubits 0, 2": r"Random $\U(4)_{a,c}$",
    "random gate controlled by qubit 0": r"Random $\diag(\U(4),\U(4))$",
    "Toffoli between random local gates": r"$\U(2)^{\otimes 3}\cdot\mathrm{CCX}\cdot\U(2)^{\otimes 3}$",
    "Toffoli times a random gate on qubits 1, 2": r"$\U(4)_{b,c}\cdot\mathrm{CCX}_{a,b,c}$",
    "random diagonal": "Random diagonal",
    "random real orthogonal": r"Random $\mathrm{SO}(8)$",
    "random permutation 1": "Random permutation 1",
    "random permutation 2": "Random permutation 2",
    "block-diagonal permutation": "Block-diagonal permutation",
}

#: The structured targets in the comparison with Qcircuits, a selection of those above.
COMPARED = ("Toffoli", "CCZ", "Fredkin", "Margolus", "SWAP of qubits 0 and 2", "random gate on qubits 0, 1",
            "random diagonal", "block-diagonal permutation", "QFT", "cyclic shift of the qubits",
            "random real orthogonal")  # fmt: skip


def _read(name: str) -> list[dict]:
    with open(ROOT / "results" / name) as file:
        return list(csv.DictReader(file))


def _routes(rows: list[dict]) -> str:
    """The routes with their numbers of targets, or only the route if there is one."""
    counter = Counter(ROUTES[r["route"]] for r in rows)
    if len(counter) == 1:
        return next(iter(counter))
    return ", ".join(
        f"{route} ({count:,})".replace(",", "{,}") for route, count in sorted(counter.items(), reverse=True)
    )


def _counts(rows: list[dict]) -> str:
    counts = sorted({int(r["cnots"]) for r in rows})
    return f"{counts[0]}" if len(counts) == 1 else f"{counts[0]}--{counts[-1]}"


def _sci(x: float) -> str:
    if x == 0:
        return "0"
    mantissa, exponent = f"{x:.1e}".split("e")
    return rf"${mantissa}{{\times}}10^{{{int(exponent)}}}$"


def _table(columns: str, head: list[str], *groups: list[str]) -> str:
    """Rows without their line ends; a rule after the head and between the groups."""
    parts = [" \\\\\n".join(rows) for rows in (head, *groups)]
    body = " \\\\\n\\colrule\n".join(parts)
    table = f"\\begin{{tabular}}{{{columns}}}\n{body} \\\\\n\\end{{tabular}}"
    return f"\\begin{{ruledtabular}}\n{table}\n\\end{{ruledtabular}}\n"


def _seconds(x: float) -> str:
    return f"{x:.3f}" if x < 0.1 else f"{x:.2f}" if x < 1 else f"{x:.1f}" if x < 10 else f"{x:.0f}"


def haar(sixteen: list[dict], adaptive: list[dict]) -> str:
    columns = []
    for rows in ([r for r in some if r["kind"] == "haar"] for some in (sixteen, adaptive)):
        times, counts = np.array([float(r["seconds"]) for r in rows]), Counter(int(r["cnots"]) for r in rows)
        several = ", ".join(f"{count} ({number})" for count, number in sorted(counts.items()))
        columns.append([
            f"{len(rows):,}".replace(",", "{,}"),
            f"{min(counts)} for all" if len(counts) == 1 else several,
            _routes(rows) if "route" in rows[0] else "--",
            _sci(max(float(r["error"]) for r in rows)),
            _seconds(np.median(times)),
        ])  # fmt: skip
    names = ("Targets", "CNOTs", "Routes", "Largest entry error", "Median time (s)")
    rows = [" & ".join(row) for row in zip(names, *columns, strict=True)]
    return _table("lcc", [r" & \Cref{alg:sixteen} & Search-based"], rows)


def special(sixteen: list[dict], adaptive: list[dict]) -> str:
    f = {r["name"]: r for r in adaptive if r["kind"] == "special"}
    rows = []
    for r in (r for r in sixteen if r["kind"] == "special"):
        name = SPECIAL_LABELS.get(r["name"], r["name"][0].upper() + r["name"][1:])
        cells = [f"{x['cnots']} & {_seconds(float(x['seconds']))}" for x in (r, f[r["name"]])]
        cells[0] = cells[0].replace(" & ", f" & {ROUTES[r['route']]} & ", 1)
        rows.append(f"{name} & {cells[0]} & {cells[1]}")
    head = [
        r" & \multicolumn{3}{c}{\Cref{alg:sixteen}} & \multicolumn{2}{c}{Search-based} \\"
        "\n"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}"
        "\n"
        r"Target & CNOTs & Route & Time (s) & CNOTs & Time (s)"
    ]
    return _table("lccccc", head, rows)


def near(sixteen: list[dict], adaptive: list[dict]) -> str:
    rows: dict[str, list[str]] = {}
    groups: dict[tuple, list[dict]] = {}
    for r in (r for r in sixteen if r["kind"] == "near"):
        groups.setdefault((r["name"], r["epsilon"]), []).append(r)
    for (name, epsilon), group in groups.items():
        other = [r for r in adaptive if (r["kind"], r["name"], r["epsilon"]) == ("near", name, epsilon)]
        found = [r for r in other if r["cnots"]]
        cells = [_seconds(np.median([float(r["seconds"]) for r in some])) if some else "--" for some in (group, found)]
        front = f"{_counts(group)} & {_routes(group)} & {cells[0]}"
        tail = f"{_counts(found) if found else '--'} & {len(found)}/{len(other)} & {cells[1]}"
        block = rows.setdefault(name, [])
        label = "" if block else name[0].upper() + name[1:]
        block.append(rf"{label} & $10^{{{round(np.log10(float(epsilon)))}}}$ & {front} & {tail}")
    head = [
        r" & & \multicolumn{3}{c}{\Cref{alg:sixteen}} & \multicolumn{3}{c}{Search-based} \\"
        "\n"
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}"
        "\n"
        r"$G$ & $\epsilon$ & CNOTs & Routes & Time (s) & CNOTs & Found & Time (s)"
    ]
    return _table("lccccccc", head, *rows.values())


def compare(sixteen: list[dict], tahir: list[dict]) -> str:
    """Algorithm 1 against ``Exact_17_zopt`` (``Mux_Exact_8`` for controlled gates) of ``compare_tahir.py``."""

    def cells(rows: list[dict]) -> str:
        return f"{_counts(rows)} & {_seconds(np.median([float(r['seconds']) for r in rows]))}"

    seventeen = [r for r in tahir if r["method"] == "Exact_17_zopt"]
    controlled = [[r for r in tahir if r["method"] == method] for method in ("Algorithm 1", "Mux_Exact_8")]
    pairs = [("Haar random", *([r for r in rows if r["kind"] == "haar"] for rows in (sixteen, seventeen)))]
    pairs.append((r"$\diag(\U(4),\U(4))$", *controlled))
    groups = [[f"{name} & {cells(ours)} & {cells(other)}" for name, ours, other in pairs]]
    block = [r"\multicolumn{5}{l}{Structured gates of \Cref{tab:special}}"]
    exact = [[r for r in rows if r["kind"] == "special"] for rows in (sixteen, seventeen)]
    named = [(SPECIAL_LABELS[name], (name,)) for name in COMPARED]
    named.append(("Random permutations 1, 2", ("random permutation 1", "random permutation 2")))
    for label, names in named:
        ours, other = ([r for r in rows if r["name"] in names] for rows in exact)
        block.append(rf"\quad {label} & {cells(ours)} & {cells(other)}")
    groups.append(block)
    block = [r"\multicolumn{5}{l}{At a distance $\epsilon$ of $10^{-2}$ to $10^{-9}$ from}"]
    for name in ("identity", "Toffoli", "Fredkin"):
        near_by = [
            [r for r in rows if (r["kind"], r["name"]) == ("near", name) and float(r["epsilon"]) > 1e-10]
            for rows in (sixteen, seventeen)
        ]
        gate = "the identity" if name == "identity" else name
        block.append(rf"\quad {gate} & {cells(near_by[0])} & {cells(near_by[1])}")
    groups.append(block)
    head = [
        r" & \multicolumn{2}{c}{\Cref{alg:sixteen}} & \multicolumn{2}{c}{Qcircuits} \\"
        "\n"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}"
        "\n"
        r"Targets & CNOTs & Time (s) & CNOTs & Time (s)"
    ]
    return _table("lcccc", head, *groups)


def degree() -> str:
    """The passes of the recurrence for the degree, as printed by ``certificate/verify14.py``."""
    script = ROOT / "certificate" / "verify14.py"
    lines = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, text=True, check=True).stdout
    rows = []
    for line in lines.splitlines():
        if line.startswith("Euler"):
            continue
        step, keys, zero, one = line.split()
        pair = "$ab$" if int(step) % 2 else "$bc$"
        rows.append(rf"{step} & {pair} & {int(keys):,} & {zero} & {one}".replace(",", "{,}"))
    return _table("ccrcc", [r"Step $j$ & Pair & Keys & $F_j(S^\circ,0)$ & $F_j(S^\circ,1)$"], rows)


if __name__ == "__main__":
    sixteen, adaptive = _read("sixteen.csv"), _read("adaptive.csv")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "degree.tex").write_text(degree())
    for name, make in (("haar", haar), ("special", special), ("near", near)):
        (TABLES / f"{name}.tex").write_text(make(sixteen, adaptive))
        print("wrote", TABLES / f"{name}.tex")
    (TABLES / "compare.tex").write_text(compare(sixteen, _read("compare_tahir.csv")))
    print("wrote", TABLES / "compare.tex")
