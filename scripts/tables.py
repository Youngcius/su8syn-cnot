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


def _read(name: str) -> list[dict]:
    with open(ROOT / "results" / name) as file:
        return list(csv.DictReader(file))


def _routes(rows: list[dict]) -> str:
    """The routes with their numbers of targets, or only the route if there is one."""
    counter = Counter(ROUTES[r["route"]] for r in rows)
    if len(counter) == 1:
        return next(iter(counter))
    return ", ".join(f"{route} ({count})" for route, count in sorted(counter.items(), reverse=True))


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
    return f"{x:.3f}" if x < 0.1 else f"{x:.2f}" if x < 10 else f"{x:.1f}"


def haar(sixteen: list[dict], fourteen: list[dict]) -> str:
    s = [r for r in sixteen if r["kind"] == "haar"]
    f = [r for r in fourteen if r["kind"] == "haar"]
    ts, tf = np.array([float(r["seconds"]) for r in s]), np.array([float(r["seconds"]) for r in f])
    starts = np.array([int(r["starts"]) for r in f])
    radii = [float(r["radius"]) for r in f if r["radius"]]
    certify = np.array([float(r["certify_seconds"]) for r in f])
    rows = [
        ("Targets", f"{len(s)}", f"{len(f)}"),
        ("CNOTs", f"{_counts(s)} for all", f"{_counts(f)} for all"),
        ("Routes", _routes(s), "--"),
        ("Largest entry error", _sci(max(float(r["error"]) for r in s)), _sci(max(float(r["error"]) for r in f))),
        ("Median time (s)", _seconds(np.median(ts)), _seconds(np.median(tf))),
        ("99th percentile (s)", _seconds(np.quantile(ts, 0.99)), _seconds(np.quantile(tf, 0.99))),
        ("Largest time (s)", _seconds(ts.max()), _seconds(tf.max())),
        ("Starts, median (most)", "--", f"{np.median(starts):.0f} ({starts.max()})"),
        ("Certified", "--", f"{len(radii)} of {len(f)}"),
        ("Certified radius", "--", _sci(max(radii)) if radii else "--"),
        ("Time to certify (s)", "--", _seconds(np.median(certify))),
    ]
    return _table("lcc", [r" & \Cref{alg:sixteen} & 14-CNOT search"], [" & ".join(row) for row in rows])


def special(sixteen: list[dict], fourteen: list[dict]) -> str:
    f = {r["name"]: r for r in fourteen if r["kind"] == "special"}
    rows = []
    for r in (r for r in sixteen if r["kind"] == "special"):
        g = f[r["name"]]
        name, certified = r["name"][0].upper() + r["name"][1:], "yes" if g["radius"] else "no"
        errors = f"{_sci(float(r['error']))} & {_sci(float(g['error']))}"
        rows.append(f"{name} & {r['cnots']} & {ROUTES[r['route']]} & {errors} & {certified}")
    head = [
        r" & \multicolumn{3}{c}{\Cref{alg:sixteen}} & \multicolumn{2}{c}{14-CNOT search} \\"
        "\n"
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}"
        "\n"
        r"Target & CNOTs & Route & Error & Error & Certified"
    ]
    return _table("lccccc", head, rows)


def near(sixteen: list[dict], fourteen: list[dict]) -> str:
    rows: dict[str, list[str]] = {}
    groups: dict[tuple, list[dict]] = {}
    for r in (r for r in sixteen if r["kind"] == "near"):
        groups.setdefault((r["name"], float(r["epsilon"])), []).append(r)
    found: dict[tuple, list[dict]] = {}
    for r in (r for r in fourteen if r["kind"] == "near"):
        found.setdefault((r["name"], float(r["epsilon"])), []).append(r)
    names = list(dict.fromkeys(name for name, _ in groups))
    for name, epsilon in sorted(groups.keys() | found.keys(), key=lambda key: (names.index(key[0]), -key[1])):
        group = groups.get((name, epsilon))
        if group:
            error = _sci(max(float(r["error"]) for r in group))
            time = _seconds(np.median([float(r["seconds"]) for r in group]))
            front = f"{_counts(group)} & {_routes(group)} & {error} & {time}"
        else:
            front = "-- & -- & -- & --"
        other = found.get((name, epsilon))
        if other:
            starts = np.median([int(r["starts"]) for r in other])
            certified = sum(bool(r["radius"]) for r in other)
            time = _seconds(np.median([float(r["seconds"]) for r in other]))
            tail = rf"{time} & {starts:.0f} & {certified}/{len(other)}"
        else:
            tail = "-- & -- & --"
        block = rows.setdefault(name, [])
        label = "" if block else name[0].upper() + name[1:]
        distance = rf"$10^{{{round(np.log10(epsilon))}}}$"
        block.append(rf"{label} & {distance} & {front} & {tail}")
    head = [
        r" & & \multicolumn{4}{c}{\Cref{alg:sixteen}} & \multicolumn{3}{c}{14-CNOT search} \\"
        "\n"
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}"
        "\n"
        r"$G$ & $\epsilon$ & CNOTs & Routes & Error & Time (s) & Time (s) & Starts & Certified"
    ]
    return _table("lcccccccc", head, *rows.values())


def compare(sixteen: list[dict], tahir: list[dict]) -> str:
    """Algorithm 1 against ``Exact_17_zopt`` (``Mux_Exact_8`` for controlled gates) of ``compare_tahir.py``."""

    def cells(rows: list[dict]) -> str:
        return f"{_counts(rows)} & {_seconds(np.median([float(r['seconds']) for r in rows]))}"

    seventeen = [r for r in tahir if r["method"] == "Exact_17_zopt"]
    controlled = [[r for r in tahir if r["method"] == method] for method in ("Algorithm 1", "Mux_Exact_8")]
    pairs = [("Haar random", *([r for r in rows if r["kind"] == "haar"] for rows in (sixteen, seventeen)))]
    pairs.append(("Controlled by $a$", *controlled))
    groups = [[f"{name} & {cells(ours)} & {cells(other)}" for name, ours, other in pairs]]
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
    """The passes of the recurrence (6), as printed by ``certificate/verify14.py``."""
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
    sixteen, fourteen = _read("sixteen.csv"), _read("fourteen.csv")
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "degree.tex").write_text(degree())
    for name, make in (("haar", haar), ("special", special), ("near", near)):
        (TABLES / f"{name}.tex").write_text(make(sixteen, fourteen))
        print("wrote", TABLES / f"{name}.tex")
    (TABLES / "compare.tex").write_text(compare(sixteen, _read("compare_tahir.csv")))
    print("wrote", TABLES / "compare.tex")
