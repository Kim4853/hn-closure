#!/usr/bin/env python3
"""3x5 overview of DVM density for the final Ex1-3 references (data/optionC/test_p15, all 50^2) at t=0.1,...,0.5."""
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
cases = [("ex1_mixture", r"Experiment 1, $\sigma=2$"), ("ex2_blob", r"Experiment 2, $\sigma=10$"), ("ex3_ring", r"Experiment 3, $\sigma=8$")]
import sys
times = [0.1, 0.2, 0.3, 0.4, 0.5]
out = sys.argv[1] if len(sys.argv) > 1 else "figures_optionC/dvm_overview_ex123"
with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9}):
    fig, axes = plt.subplots(3, 5, figsize=(15, 9.2), layout="constrained")
    for row, (name, title) in enumerate(cases):
        d = np.load(f"data/optionC/test_p15/{name}/solution_snapshots.npz")
        x = d["x"]; rho = d["moments"][:, 0]
        for col, t in enumerate(times):
            k = int(np.argmin(abs(d["time"] - t)))
            ax = axes[row, col]
            c = ax.contourf(x, x, rho[k].T, 40, cmap="jet")
            fig.colorbar(c, ax=ax, shrink=0.85)
            ax.set(aspect="equal", title=rf"$t={t:g}$", xlabel="$x$", ylabel="$y$" if col == 0 else None)
        axes[row, 0].annotate(title, xy=(-0.42, 0.5), xycoords="axes fraction", rotation=90, va="center", ha="center", fontsize=11)

    fig.savefig(out + ".png", dpi=150)
    fig.savefig(out + ".pdf")
