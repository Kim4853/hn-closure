#!/usr/bin/env python3
"""Training history of the HN closure (both training runs joined on one iteration axis).

usage: plot_closure_loss.py <run dir> <output pdf>
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run, out = Path(sys.argv[1]), Path(sys.argv[2])
stages = [np.genfromtxt(run / f"stage{k}/history.csv", delimiter=",", names=True) for k in (1, 2)]
offset = len(stages[0])
config = json.loads((run / "stage1/config.json").read_text())
per_epoch = math.ceil(config["train_samples"] / config["batch_size"])  # optimizer steps per epoch
epoch = np.concatenate([stages[0]["epoch"], stages[1]["epoch"] + offset])
iteration = epoch * per_epoch
train = np.concatenate([s["train_normalized_mse"] for s in stages])
test = np.concatenate([s["test_normalized_mse"] for s in stages])
with plt.rc_context({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10,
                     "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True}):
    fig, ax = plt.subplots(figsize=(5.2, 3.4), layout="constrained")
    ax.semilogy(iteration, train, color="#0000ff", lw=1.3, label="Training")
    ax.semilogy(iteration, test, color="#ff0000", lw=1.3, ls="--", label="Test")
    ax.set(xlabel="Iteration", ylabel=r"Loss $\mathcal{L}_{\mathrm{cl}}$", xlim=(0, iteration.max()))
    ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
    ax.legend(frameon=False, loc="center right")
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=200)
print("iterations/epoch", per_epoch, "total", iteration.max(), "final train", train[-1], "test", test[-1], "first", train[0], test[0])
