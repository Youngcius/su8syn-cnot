"""The figures of the manuscript that are plots: ``runtime.pdf``, the distribution of running times on Haar-random
targets (from ``results``), and ``roots.pdf``, the roots of the cubic of Section II on the way from ``y`` to ``y^⊥``."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "manuscript" / "figures"
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from su8syn import sixteen  # noqa: E402
from targets import haar  # noqa: E402


def _times(name: str, column: str) -> np.ndarray:
    with open(ROOT / "results" / name) as file:
        return np.sort([float(r[column]) for r in csv.DictReader(file) if r["kind"] == "haar"])


def roots(seed: int = 34, lift: int = 0, steps: int = 1500) -> None:
    """Above: moduli of the three roots at one of the four points of the curve ``det A = 0`` above the arc from ``y`` to
    ``y^⊥``. Below: how many of them lie inside the unit circle."""
    rng = np.random.default_rng(seed)
    target, y = haar(rng), sixteen._random(rng)
    root, parameters = np.sqrt(np.linalg.det(target)), np.linspace(0, 1, steps)
    x, moduli = None, []
    for t in parameters:
        arc = np.cos(np.pi / 2 * t) * y + np.sin(np.pi / 2 * t) * sixteen._orthogonal(y)
        points = sixteen._points(target, arc, root)
        point = points[lift] if x is None else max(points, key=lambda p: abs(np.vdot(x, p.fx[:, 0])))
        x = point.fx[:, 0]
        moduli.append(np.sort(np.abs(np.roots(sixteen._cubic(point)))))
    moduli = np.array(moduli)
    index = (moduli < 1).sum(axis=1)
    jumps = np.flatnonzero(np.diff(index))
    assert index[0] == 1 and index[-1] == 2
    figure, (above, below) = plt.subplots(
        2, 1, sharex=True, figsize=(3.4, 2.7), height_ratios=(3, 1), constrained_layout=True
    )
    above.plot(parameters, moduli, color="#1f5aa6", lw=1.1)
    above.axhline(1, color="black", lw=0.6, zorder=0)
    above.plot((parameters[jumps] + parameters[jumps + 1]) / 2, np.ones(len(jumps)), "o", color="#b8420f", ms=4)
    above.set_yscale("log")
    above.set_ylim(3e-2, 3e1)
    above.set_ylabel("Modulus of the roots")
    below.step(parameters, index, color="#1f5aa6", lw=1.1, where="mid")
    below.set_ylim(-0.3, 3.3)
    below.set_yticks(range(4))
    below.set_xlim(0, 1)
    below.set_ylabel("$N$")
    below.set_xlabel(r"Position $t$ on the arc from $y$ to $y^\perp$")
    for axes in (above, below):
        axes.grid(alpha=0.3, lw=0.4)
    figure.savefig(FIGURES / "roots.pdf")
    print("wrote", FIGURES / "roots.pdf", "with", len(jumps), "jumps")


def runtime() -> None:
    figure, axes = plt.subplots(figsize=(3.4, 2.4), constrained_layout=True)
    curves = [
        ("sixteen.csv", "seconds", "Algorithm 1 (16 CNOTs)", "#1f5aa6", "-"),
        ("fourteen.csv", "seconds", "Fourteen-CNOT search", "#b8420f", "-"),
        ("fourteen.csv", "certify_seconds", "Its certificate", "#b8420f", "--"),
    ]
    for name, column, label, color, style in curves:
        times = _times(name, column)
        axes.step(times, np.arange(1, len(times) + 1) / len(times), where="post", color=color, ls=style, lw=1.1,
                  label=f"{label}, {len(times)} targets")  # fmt: skip
    axes.set_xscale("log")
    axes.set_xlabel("Time per target (s), one core")
    axes.set_ylabel("Fraction of targets")
    axes.set_ylim(0, 1.02)
    axes.grid(alpha=0.3, lw=0.4)
    axes.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=7)
    figure.savefig(FIGURES / "runtime.pdf")
    print("wrote", FIGURES / "runtime.pdf")


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.6})
    FIGURES.mkdir(parents=True, exist_ok=True)
    runtime()
    roots()
