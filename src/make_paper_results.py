#!/usr/bin/env python3
"""Paper figures and tables for Experiments 1-3 from one evaluation directory.

usage: make_paper_results.py <eval dir> [output dir (default: results)]
  <eval dir> contains ex{1,2,3}_{hn,p3,p7,p15}/solution_t*.npz and metrics.json
  (written by scripts/03_evaluate.sh).

Writes <output dir>/Figures/[ExK]_density_comparison.pdf (7 x 5 panels: reference, then solution
and absolute difference of HN-DG, P3-DG, P15-DG at t=0.1,...,0.5) and the LaTeX bodies of the
error tables (Extended Data Tables) to <output dir>/tables/exK_errors.tex.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parents[1]
EVAL = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results"
FIGURES = OUT / "Figures"
TIMES = ["0.1", "0.2", "0.3", "0.4", "0.5"]
METHODS = [("hn", "HN-DG", 10), ("p3", r"$P_3$-DG", 10), ("p7", r"$P_7$-DG", 36), ("p15", r"$P_{15}$-DG", 136)]
TABLE_NAMES = {"hn": "HN-DG ($N=3$)", "p3": "$P_3$", "p7": "$P_7$", "p15": "$P_{15}$"}
EXAMPLES = {1: "ex1_mixture", 2: "ex2_blob", 3: "ex3_ring"}


def load(example, method, time):
    with np.load(EVAL / f"ex{example}_{method}" / f"solution_t{time}.npz") as data:
        return data["prediction"][..., 0], data["dvm"][..., 0]


FIG_METHODS = [("hn", r"HN-DG ($N=3$)"), ("p3", r"$P_3$-DG"), ("p15", r"$P_{15}$-DG")]


def figure(example):
    reference = {t: load(example, "hn", t)[1] for t in TIMES}
    solutions = {(m, t): load(example, m, t)[0] for m, _ in FIG_METHODS for t in TIMES}
    # Explicit layout in inches: a solution and its difference sit close together (small gap),
    # and consecutive methods are separated by a larger gap.
    left, right, col_gap = 0.85, 0.08, 0.10
    panel = (8.6 - left - right - (len(TIMES) - 1) * col_gap) / len(TIMES)
    small, large = 0.04, 0.20
    top_bar, bottom_bar, title = 0.62, 0.42, 0.24
    rows = []  # (kind, method index, y offset from top)
    y = top_bar + title
    rows.append(("ref", None, y)); y += panel
    for k in range(len(FIG_METHODS)):
        y += large; rows.append(("sol", k, y)); y += panel
        y += small; rows.append(("diff", k, y)); y += panel
    height = y + bottom_bar
    width = 8.6

    def box(x0, y0, w, h):  # inches from top-left -> figure fraction
        return [x0 / width, 1 - (y0 + h) / height, w / width, h / height]

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9}):
        fig = plt.figure(figsize=(width, height))
        for column, t in enumerate(TIMES):
            x = left + column * (panel + col_gap)
            ref = reference[t]
            # Solutions share the reference color range of the column; values outside are clipped.
            sol_kw = dict(cmap="jet", vmin=ref.min(), vmax=ref.max(), origin="lower", extent=(0, 1, 0, 1), interpolation="nearest")
            diffs = [np.abs(solutions[(m, t)] - ref) for m, _ in FIG_METHODS]
            top = max(d.max() for d in diffs)
            # Absolute differences share a logarithmic range per column (four decades).
            diff_kw = dict(cmap="magma", norm=LogNorm(vmin=top * 1e-4, vmax=top), origin="lower", extent=(0, 1, 0, 1), interpolation="nearest")
            for kind, k, y0 in rows:
                ax = fig.add_axes(box(x, y0, panel, panel))
                ax.set_xticks([]); ax.set_yticks([])
                if kind == "ref":
                    image = ax.imshow(ref.T, **sol_kw)
                    ax.set_title(rf"$t={t}$", fontsize=10)
                elif kind == "sol":
                    ax.imshow(solutions[(FIG_METHODS[k][0], t)].T, **sol_kw)
                else:
                    diff_image = ax.imshow(np.maximum(diffs[k], top * 1e-4).T, **diff_kw)
                if column == 0:
                    ax.set_ylabel({"ref": "Reference (DVM)", "sol": "Solution", "diff": "Abs. difference"}[kind], fontsize=8)
                    if kind == "sol":
                        ax.annotate(FIG_METHODS[k][1], xy=(-0.36, -small / (2 * panel)), xycoords="axes fraction", rotation=90,
                                    ha="center", va="center", fontsize=10, fontweight="bold")
            cbar_top = fig.add_axes(box(x + 0.05 * panel, top_bar - 0.22, 0.9 * panel, 0.09))
            fig.colorbar(image, cax=cbar_top, orientation="horizontal", extend="both", format="%.3f")
            cbar_top.xaxis.set_ticks_position("top"); cbar_top.tick_params(labelsize=6.5, rotation=45)
            cbar_bottom = fig.add_axes(box(x + 0.05 * panel, height - bottom_bar + 0.08, 0.9 * panel, 0.09))
            fig.colorbar(diff_image, cax=cbar_bottom, orientation="horizontal").ax.tick_params(labelsize=6.5)
        FIGURES.mkdir(parents=True, exist_ok=True)
        out = FIGURES / f"[Ex{example}]_density_comparison.pdf"
        fig.savefig(out)
        fig.savefig(out.with_suffix(".png"), dpi=130)
        plt.close(fig)
    return out


def sci(value):
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def table_body(example):
    lines = [r"\hline", r"Method & Moments & Error & $t=0.1$ & $t=0.2$ & $t=0.3$ & $t=0.4$ & $t=0.5$ & Time (s) \\", r"\hline"]
    for m, _, moments in METHODS:
        metrics = json.loads((EVAL / f"ex{example}_{m}" / "metrics.json").read_text())["times"]
        e_rho = " & ".join(sci(metrics[t]["density_relative_l2"]) for t in TIMES)
        e_drho = " & ".join(sci(metrics[t]["density_perturbation_relative_l2"]) for t in TIMES)
        wall = metrics["0.5"]["wall_clock_s"]
        lines.append(rf"\multirow{{2}}{{*}}{{{TABLE_NAMES[m]}}} & \multirow{{2}}{{*}}{{${moments}$}} & $E_\rho$ & {e_rho} & \multirow{{2}}{{*}}{{${wall:.0f}$}} \\")
        lines.append(rf" & & $E_{{\delta\rho}}$ & {e_drho} & \\")
        lines.append(r"\hline")
    return "\n".join(lines)


def write_tables():
    tables = OUT / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for example in EXAMPLES:
        path = tables / f"ex{example}_errors.tex"
        path.write_text(table_body(example) + "\n")
        print("wrote", path)


if __name__ == "__main__":
    for example in EXAMPLES:
        print("wrote", figure(example))
    write_tables()
