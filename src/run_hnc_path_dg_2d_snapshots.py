#!/usr/bin/env python3
"""Run partially conservative DG and compare cell averages with projected DVM."""
from __future__ import annotations

import argparse
import time as time_module
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from bte_hnc_path_dg_2d import ClassicalClosure, LearnedClosure, PathDG2D, project_periodic_field
from train_linear_bte_hnc_2d_n3 import moment_indices


ROOT = Path(__file__).resolve().parents[1]


def plot_comparison(reference, prediction, x, time, label, output):
    with plt.rc_context({"font.family": "serif", "font.size": 10, "xtick.direction": "in", "ytick.direction": "in"}):
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
        difference = prediction[..., 0] - reference[..., 0]
        for ax, z, title, cmap in zip(axes, [reference[..., 0], prediction[..., 0], difference],
                                       ["DVM cell average", f"{label} cell average", "Difference"], ["jet", "jet", "RdBu_r"]):
            if title == "Difference":
                bound = max(float(np.abs(z).max()), 1e-14)
                levels = np.linspace(-bound, bound, 41)
            else:
                lo, hi = float(z.min()), float(z.max())
                levels = np.linspace(lo - 1e-14, hi + 1e-14, 41)
            contour = ax.contourf(x, x, z.T, levels=levels, cmap=cmap)
            ax.set(xlabel="$x$", ylabel="$y$", title=title, aspect="equal")
            fig.colorbar(contour, ax=ax, shrink=0.9)
        fig.suptitle(rf"2D linear BTE, $t={time:g}$, {len(x)} $\times$ {len(x)} cells")
        fig.savefig(Path(str(output) + ".png"), dpi=300)
        fig.savefig(Path(str(output) + ".pdf"))
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=25)
    parser.add_argument("--degree", type=int, default=1, choices=(0, 1, 2))
    parser.add_argument("--cfl", type=float, default=0.15)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--closure", choices=("hnc", "p3", "pn"), default="hnc")
    parser.add_argument("--order", type=int, default=3, help="classical P_N truncation order for --closure pn")
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--times", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5])
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/hn_closure_n3.pt")
    parser.add_argument("--data", type=Path, default=ROOT / "data/optionC/test_p15/ex1_mixture/solution_snapshots.npz")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=100000)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    order = 3 if args.closure in ("hnc", "p3") else args.order
    indices = moment_indices(order)
    with np.load(args.data) as data:
        lookup = [tuple(pair) for pair in data["moment_indices"]]
        selected = [lookup.index(index) for index in indices]
        fields = np.moveaxis(data["moments"][:, selected], 1, -1).copy()
        data_times = data["time"].copy()
        for key in ("x", "y"):
            coordinate = data[key]
            if not np.allclose(coordinate, np.arange(len(coordinate)) / len(coordinate)):
                raise ValueError("Expected periodic DVM point grid without duplicate endpoint")
    if not np.isclose(data_times[0], 0):
        raise ValueError("DVM trajectory must include t=0")
    for time in args.times:
        if time <= 0 or not np.any(np.isclose(data_times, time, rtol=0, atol=1e-10)):
            raise ValueError(f"Requested time {time} is absent from DVM data")
    closure = LearnedClosure(args.checkpoint, device) if args.closure == "hnc" else ClassicalClosure(device, order)
    solver = PathDG2D(args.size, closure, degree=args.degree)
    initial = project_periodic_field(solver, fields[0])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    label = f"{'HNC' if args.closure == 'hnc' else f'P{order}'} DG Q{args.degree}"
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(scheme="partially conservative modal DG, path Rusanov, SSPRK3, Strang collision",
                  path_quadrature=4, volume_quadrature_per_axis=len(solver.nodes), precision="float64 DG; float32 neural inference and closure linear algebra (A returned in float64, known rows exact)", wave_speed="exact spectral radius of the symmetrized closure matrix",
                  spatial_basis="tensor Legendre Qp", center_grid="x=i/size, periodic cells centered on DVM points",
                  comparison="DG cell averages against quadrature averages of Fourier interpolated DVM")
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    metrics = {"config": config, "times": {}}
    initial_mass = float(initial[:, :, 0, 0].mean())
    x = np.arange(args.size) / args.size

    excluded = [0.0]  # time spent in this callback (metrics, files, plots); not part of the solver wall clock

    def save(time, coefficients, step_info):
        if device.type == "cuda":
            torch.cuda.synchronize()
        callback_start = time_module.perf_counter()
        reference_number = int(np.argmin(abs(data_times - time)))
        reference_coeff = project_periodic_field(solver, fields[reference_number])
        reference = reference_coeff[:, :, 0].cpu().numpy()
        state = coefficients[:, :, 0].cpu().numpy()
        error = np.linalg.norm((state - reference).reshape(-1, len(indices)), axis=0) / np.maximum(np.linalg.norm(reference.reshape(-1, len(indices)), axis=0), 1e-14)
        fluctuation = reference[..., 0] - reference[..., 0].mean()
        fluctuation_error = float(np.linalg.norm(state[..., 0] - reference[..., 0]) / max(np.linalg.norm(fluctuation), 1e-14))
        entry = {"relative_l2": {f"m{a}{b}": float(e) for (a, b), e in zip(indices, error)},
                 "density_relative_l2": float(error[0]), "density_perturbation_relative_l2": fluctuation_error,
                 "mass_drift": float(state[..., 0].mean() - initial_mass),
                 "wall_clock_s": callback_start - clock_start - excluded[0], **step_info}
        metrics["times"][f"{time:g}"] = entry
        # Save solution and metrics before plotting, so an interrupted run retains snapshots.
        np.savez_compressed(args.output_dir / f"solution_t{time:g}.npz", coefficients=coefficients.cpu().numpy(),
                            prediction=state, dvm=reference, x=x, y=x, time=time, moment_indices=indices,
                            degree=args.degree, comparison="cell averages")
        (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        plot_comparison(reference, state, x, time, label, args.output_dir / f"density_vs_dvm_t{time:g}")
        print(f"saved t={time:g}, density relative L2={error[0]:.6g}, fluctuation relative L2={fluctuation_error:.6g}, mass drift={entry['mass_drift']:.3e}", flush=True)
        excluded[0] += time_module.perf_counter() - callback_start

    with torch.inference_mode():
        print(f"starting {label}: {args.size}x{args.size}, device={device}, CFL={args.cfl}", flush=True)
        clock_start = time_module.perf_counter()
        save(0.0, initial, {"step": 0})  # its own time is excluded, so the clock starts with the solver
        solver.solve(initial, args.times, args.sigma, args.cfl, callback=save, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
