#!/usr/bin/env python3
"""Generate a strong multimode 2D2V linear Boltzmann DVM trajectory."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MOMENT_INDICES = tuple((px, degree - px) for degree in range(8) for px in range(degree, -1, -1))


def normalized_hermite(velocity: np.ndarray, maximum_order: int) -> np.ndarray:
    values = np.empty((maximum_order + 1, velocity.size), dtype=np.float64)
    values[0] = 1.0
    values[1] = math.sqrt(2.0) * velocity
    for order in range(1, maximum_order):
        values[order + 1] = (
            math.sqrt(2.0 / (order + 1)) * velocity * values[order]
            - math.sqrt(order / (order + 1)) * values[order - 1]
        )
    return values


def collision_step(g: np.ndarray, weights: np.ndarray, sigma: float, dt: float) -> np.ndarray:
    density = np.einsum("i,j,ijxy->xy", weights, weights, g, optimize=True)
    return density[None, None] + math.exp(-sigma * dt) * (g - density[None, None])


def moments(g: np.ndarray, weights: np.ndarray, hermite: np.ndarray) -> np.ndarray:
    fields = []
    for px, py in MOMENT_INDICES:
        fields.append(np.einsum("i,j,i,j,ijxy->xy", weights, weights, hermite[px], hermite[py], g, optimize=True))
    return np.stack(fields)


def initial_distribution(x: np.ndarray, y: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """A positive shifted Maxwellian mixture with several active Hermite orders."""
    xx, yy = np.meshgrid(x, y, indexing="ij")
    mixing = 0.3 + 0.15 * np.sin(2.0 * math.pi * xx) * np.sin(2.0 * math.pi * yy)
    ux = 0.5 * np.sin(2.0 * math.pi * yy)
    uy = 0.4 * np.cos(2.0 * math.pi * xx)
    vx, vy = np.meshgrid(velocity, velocity, indexing="ij")
    shifted_maxwellian_ratio = np.exp(
        2.0 * (vx[:, :, None, None] * ux[None, None] + vy[:, :, None, None] * uy[None, None])
        - ux[None, None] ** 2
        - uy[None, None] ** 2
    )
    return (1.0 + 0.25 * np.sin(2.0 * math.pi * xx) * np.sin(2.0 * math.pi * yy))[None, None] * (1.0 - mixing[None, None] + mixing[None, None] * shifted_maxwellian_ratio)


def plot_snapshot(x: np.ndarray, y: np.ndarray, values: np.ndarray, output: Path, sigma: float) -> None:
    labels = [r"$m_{00}=\rho$"] + [rf"$m_{{{px}{py}}}$" for px, py in MOMENT_INDICES[1:10]]
    with plt.rc_context({"font.family": "serif", "font.size": 9, "axes.labelsize": 10, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True}):
        figure, axes = plt.subplots(2, 5, figsize=(12.5, 4.8), constrained_layout=True)
        for axis, field, label in zip(axes.ravel(), values[:10], labels):
            contour = axis.contourf(x, y, field.T, levels=40, cmap="RdBu_r")
            axis.set_aspect("equal")
            axis.set_title(label)
            axis.set_xlabel(r"$x$")
            axis.set_ylabel(r"$y$")
            figure.colorbar(contour, ax=axis, shrink=0.86)
        figure.suptitle(rf"2D2V linear BTE DVM: shifted Maxwellian mixture, $\sigma={sigma:g}$, $t=0.5$", y=1.02)
        figure.savefig(output, dpi=600, bbox_inches="tight")
        figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/linear_bte_2d2v_sigma2_multimode_deg7"))
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--nx", type=int, default=100)
    parser.add_argument("--ny", type=int, default=100)
    parser.add_argument("--nv", type=int, default=12)
    parser.add_argument("--final-time", type=float, default=0.5)
    parser.add_argument("--snapshots", type=int, default=6)
    args = parser.parse_args()
    if args.snapshots < 2:
        raise ValueError("snapshots must be at least two")

    x, y = np.arange(args.nx, dtype=np.float64) / args.nx, np.arange(args.ny, dtype=np.float64) / args.ny
    velocity, raw_weights = np.polynomial.hermite.hermgauss(args.nv)
    weights = raw_weights / math.sqrt(math.pi)
    hermite = normalized_hermite(velocity, 7)
    dt = 0.1 / max(args.nx, args.ny)
    steps = round(args.final_time / dt)
    if not np.isclose(steps * dt, args.final_time, rtol=0.0, atol=1.0e-12):
        raise ValueError("final-time must be an integer multiple of 0.1 / max(nx, ny)")
    kx = 2.0 * math.pi * np.fft.fftfreq(args.nx, d=1.0 / args.nx)
    ky = 2.0 * math.pi * np.fft.fftfreq(args.ny, d=1.0 / args.ny)
    phase = np.exp(-1j * dt * (velocity[:, None, None, None] * kx[None, None, :, None] + velocity[None, :, None, None] * ky[None, None, None, :]))
    g = initial_distribution(x, y, velocity)
    save_steps = set(np.rint(np.linspace(0, steps, args.snapshots)).astype(int).tolist())
    saved_times, saved_moments = [], []
    for step in range(steps + 1):
        if step in save_steps:
            saved_times.append(step * dt)
            saved_moments.append(moments(g, weights, hermite))
        if step == steps:
            break
        g = collision_step(g, weights, args.sigma, 0.5 * dt)
        g = np.fft.ifft2(np.fft.fft2(g, axes=(-2, -1)) * phase, axes=(-2, -1)).real
        g = collision_step(g, weights, args.sigma, 0.5 * dt)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    moment_values = np.stack(saved_moments)
    np.savez_compressed(args.output_dir / "solution_snapshots.npz", x=x, y=y, time=np.asarray(saved_times), moments=moment_values, moment_indices=np.asarray(MOMENT_INDICES))
    metadata = {
        "equation": "f_t + vx f_x + vy f_y = sigma (M rho - f)",
        "equilibrium": "M(vx, vy) = exp(-(vx^2 + vy^2)) / pi",
        "initial_condition": "[1-g(x,y)] M(v) + g(x,y) M(v-u(x,y)); g=0.3+0.15 sin(2 pi x) sin(2 pi y), ux=0.5 sin(2 pi y), uy=0.4 cos(2 pi x)",
        "boundary": "periodic on [0,1]^2",
        "sigma": args.sigma,
        "nx": args.nx,
        "ny": args.ny,
        "nv_per_direction": args.nv,
        "dt": dt,
        "final_time": args.final_time,
        "saved_times": saved_times,
        "time_integrator": "Strang splitting with exact Fourier transport and exact collision",
        "moment_indices": MOMENT_INDICES,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    plot_snapshot(x, y, moment_values[-1], args.output_dir / "moments_t0500.png", args.sigma)
    print(f"saved {args.output_dir}")


if __name__ == "__main__":
    main()
