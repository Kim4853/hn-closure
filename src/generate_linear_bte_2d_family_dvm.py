#!/usr/bin/env python3
"""2D2V linear BTE DVM trajectories for the three Option-C initial-distribution families.

Same scheme as generate_linear_bte_2d_multimode_density_dvm_deg7.py: Strang splitting of
exact Fourier transport and exact collision, tensor Gauss-Hermite velocity nodes, moments
through degree 7. g = f / M_2 is evolved on the nodes (weights normalized to sum to one).

Families (Table tab:exp_ic_families):
  mixture: rho0 [(1-g) M(v) + g M(v - w)], Eq. (2d_mixture_initial_general)
  blob:    rho0 M,  rho0 = 1 + A exp(-d_per(x, xc)^2 / 2 w^2)
  ring:    rho0 M,  rho0 = 1 + A exp(-(d_per(x, xc) - r0)^2 / 2 w^2)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from generate_linear_bte_2d_multimode_density_dvm_deg7 import MOMENT_INDICES, normalized_hermite


def velocity_grid(kind: str, nv: int = 16, n_theta: int = 128, n_r: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat velocity nodes (vx, vy) and weights w with sum_j w_j g(v_j) ~ int g M_2 dv.

    gh:    tensor Gauss-Hermite, w = w_i w_j / pi.
    polar: v = r (cos th, sin th); with s = r^2, int g M_2 dv = (1/2pi) int_0^inf e^{-s} ds int_0^{2pi} g dth.
           Gauss-Laguerre in s (n_r nodes) x uniform th_k = 2pi (k + 1/2) / n_theta; w = w_s / n_theta.
           Exact for polynomial g M_2 integrands of total degree <= min(4 n_r - 2, n_theta - 1).
    """
    if kind == "gh":
        z, wz = np.polynomial.hermite.hermgauss(nv)
        vx, vy = np.meshgrid(z, z, indexing="ij")
        return vx.ravel(), vy.ravel(), (np.outer(wz, wz) / math.pi).ravel()
    if kind == "polar":
        s, ws = np.polynomial.laguerre.laggauss(n_r)
        theta = 2.0 * math.pi * (np.arange(n_theta) + 0.5) / n_theta
        r = np.sqrt(s)
        vx = (r[:, None] * np.cos(theta)[None, :]).ravel()
        vy = (r[:, None] * np.sin(theta)[None, :]).ravel()
        return vx, vy, np.repeat(ws / n_theta, n_theta)
    if kind == "polar_gl":
        # Gauss-Legendre in r on [0, r_max]: int g M_2 dv = (1/2pi) int dth int 2 r e^{-r^2} g dr, weights renormalized to sum 1.
        r_max = 8.0
        z, wz = np.polynomial.legendre.leggauss(n_r)
        r = 0.5 * r_max * (z + 1.0)
        wr = 0.5 * r_max * wz * 2.0 * r * np.exp(-r ** 2)
        wr /= wr.sum()
        theta = 2.0 * math.pi * (np.arange(n_theta) + 0.5) / n_theta
        vx = (r[:, None] * np.cos(theta)[None, :]).ravel()
        vy = (r[:, None] * np.sin(theta)[None, :]).ravel()
        return vx, vy, np.repeat(wr / n_theta, n_theta)
    raise ValueError(kind)


def moment_indices_upto(order: int) -> tuple:
    """Same ordering as MOMENT_INDICES (degree, then px descending); order 7 reproduces it."""
    return tuple((px, degree - px) for degree in range(order + 1) for px in range(degree, -1, -1))


def moment_matrix(vx: np.ndarray, vy: np.ndarray, w: np.ndarray, order: int = 7) -> np.ndarray:
    hx, hy = normalized_hermite(vx, order), normalized_hermite(vy, order)
    return np.stack([w * hx[px] * hy[py] for px, py in moment_indices_upto(order)])  # [moment, node]


def periodic_offsets(x: np.ndarray, y: np.ndarray, center: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    xx, yy = np.meshgrid(x, y, indexing="ij")
    dx = np.mod(xx - center[0] + 0.5, 1.0) - 0.5
    dy = np.mod(yy - center[1] + 0.5, 1.0) - 0.5
    return dx, dy


def initial_ratio(family: str, params: dict, x: np.ndarray, y: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """g0 = f0 / M_2 on [node, x, y]."""
    if family == "mixture":
        xx, yy = np.meshgrid(x, y, indexing="ij")
        k, px, py = params["k"], params["phi_x"], params["phi_y"]
        sx = np.sin(2.0 * math.pi * k * xx + px)
        sy = np.sin(2.0 * math.pi * k * yy + py)
        rho = 1.0 + params["a_rho"] * sx * sy
        mixing = 0.3 + params["a_g"] * sx * sy
        ux = params["w_x"] * sy
        uy = params["w_y"] * np.cos(2.0 * math.pi * k * xx + px)
        shifted = np.exp(2.0 * (vx[:, None, None] * ux[None] + vy[:, None, None] * uy[None]) - ux[None] ** 2 - uy[None] ** 2)
        return rho[None] * (1.0 - mixing[None] + mixing[None] * shifted)
    dx, dy = periodic_offsets(x, y, tuple(params["x_c"]))
    distance = np.sqrt(dx ** 2 + dy ** 2)
    if family == "blob":
        rho = 1.0 + params["A"] * np.exp(-distance ** 2 / (2.0 * params["w"] ** 2))
    elif family == "ring":
        rho = 1.0 + params["A"] * np.exp(-(distance - params["r0"]) ** 2 / (2.0 * params["w"] ** 2))
    else:
        raise ValueError(family)
    return np.broadcast_to(rho[None], (len(vx), *rho.shape)).copy()


def generate(family: str, params: dict, sigma: float, n: int, nv: int, final_time: float, snapshot_dt: float, dt: float | None = None,
             velocity: str = "polar", n_theta: int = 128, n_r: int = 12, moment_order: int = 7) -> dict:
    x = np.arange(n, dtype=np.float64) / n
    vx, vy, weights = velocity_grid(velocity, nv, n_theta, n_r)
    projector = moment_matrix(vx, vy, weights, moment_order)
    dt = 0.1 / n if dt is None else dt
    steps = round(final_time / dt)
    stride = round(snapshot_dt / dt)
    if not (np.isclose(steps * dt, final_time, atol=1e-12) and np.isclose(stride * dt, snapshot_dt, atol=1e-12) and steps % stride == 0):
        raise ValueError("final_time and snapshot_dt must be integer multiples of dt")
    k = 2.0 * math.pi * np.fft.fftfreq(n, d=1.0 / n)
    phase = np.exp(-1j * dt * (vx[:, None, None] * k[None, :, None] + vy[:, None, None] * k[None, None, :]))
    g = initial_ratio(family, params, x, x, vx, vy)
    decay = math.exp(-sigma * 0.5 * dt)

    def collide(g):
        density = np.tensordot(weights, g, axes=1)
        return density[None] + decay * (g - density[None])

    saved_times, saved = [], []
    for step in range(steps + 1):
        if step % stride == 0:
            saved_times.append(step * dt)
            saved.append(np.tensordot(projector, g, axes=1))
        if step == steps:
            break
        g = collide(g)
        g = np.fft.ifft2(np.fft.fft2(g, axes=(-2, -1)) * phase, axes=(-2, -1)).real
        g = collide(g)
    return {"x": x, "y": x.copy(), "time": np.asarray(saved_times), "moments": np.stack(saved), "moment_indices": np.asarray(moment_indices_upto(moment_order)), "dt": dt}


def write(output_dir: Path, result: dict, family: str, params: dict, sigma: float, n: int, velocity_info: dict, final_time: float, extra: dict | None = None) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "solution_snapshots.npz", **{k: result[k] for k in ("x", "y", "time", "moments", "moment_indices")})
    metadata = {
        "equation": "f_t + vx f_x + vy f_y = sigma (M rho - f)",
        "equilibrium": "M(vx, vy) = exp(-(vx^2 + vy^2)) / pi",
        "family": family, "params": params, "sigma": sigma,
        "boundary": "periodic on [0,1]^2", "nx": n, "ny": n, "velocity_grid": velocity_info,
        "dt": result["dt"], "final_time": final_time, "saved_times": result["time"].tolist(),
        "time_integrator": "Strang splitting with exact Fourier transport and exact collision",
        "min_density": float(result["moments"][:, 0].min()),
        **(extra or {}),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ic", choices=("mixture", "blob", "ring"), required=True)
    parser.add_argument("--params", type=json.loads, required=True, help='JSON, e.g. {"A":0.5,"w":0.08,"x_c":[0.5,0.5]}')
    parser.add_argument("--sigma", type=float, required=True)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--velocity", choices=("polar", "polar_gl", "gh"), default="polar")
    parser.add_argument("--nv", type=int, default=16, help="GH nodes per axis (--velocity gh)")
    parser.add_argument("--n-theta", type=int, default=128)
    parser.add_argument("--n-r", type=int, default=12)
    parser.add_argument("--dt", type=float)
    parser.add_argument("--final-time", type=float, default=0.5)
    parser.add_argument("--snapshot-dt", type=float, default=0.02)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = generate(args.ic, args.params, args.sigma, args.n, args.nv, args.final_time, args.snapshot_dt, args.dt, args.velocity, args.n_theta, args.n_r)
    info = {"kind": args.velocity, "nv": args.nv} if args.velocity == "gh" else {"kind": args.velocity, "n_theta": args.n_theta, "n_r": args.n_r}
    write(args.output_dir, result, args.ic, args.params, args.sigma, args.n, info, args.final_time)
    print(f"saved {args.output_dir}")


if __name__ == "__main__":
    main()
