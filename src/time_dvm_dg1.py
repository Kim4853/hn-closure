#!/usr/bin/env python3
"""Wall-clock time of a standard DVM with the same DG1 discretization as the moment solvers.

Each of the 128x96 polar velocity nodes is advected by the modal Q1 DG method of PathDG2D on the
50^2 periodic mesh (upwind flux, SSPRK3, C_CFL=0.15 with the 2% margin), with exact collision steps
in the same Strang composition. Timing covers time stepping to T=0.5 only (no setup, no output),
like wall_clock_s of the DG runs. Writes data/optionC/dvm_dg1_timing.json and the cell-average
density error against the Fourier DVM reference (sanity check).

usage: CUDA_VISIBLE_DEVICES=1 python time_dvm_dg1.py [ex1_mixture ex2_blob ex3_ring]
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss, legvander, legder, legval

from generate_linear_bte_2d_family_dvm import velocity_grid, initial_ratio
from dg_element_matrices import build_element_matrices
from make_test_refs_p15 import CASES

device = torch.device("cuda")
N, P, CFL, T = 50, 1, 0.15, 0.5
TIMES = [0.1, 0.2, 0.3, 0.4, 0.5]
h = 1.0 / N
nodes, weights = leggauss(P + 2)
tensor = lambda a: torch.tensor(np.asarray(a), device=device, dtype=torch.float64)
V = legvander(nodes, P)
D = np.column_stack([legval(nodes, legder(np.eye(P + 1)[k])) for k in range(P + 1)])
phi = np.einsum("qa,rb->qrab", V, V).reshape(-1, (P + 1) ** 2)
dphi = [np.einsum("qa,rb->qrab", D, V).reshape(-1, (P + 1) ** 2) * 2 / h,
        np.einsum("qa,rb->qrab", V, D).reshape(-1, (P + 1) ** 2) * 2 / h]
wv = np.outer(weights, weights).ravel() * h ** 2 / 4
wf = weights * h / 2
el = build_element_matrices(P, P, h, h)
mass = np.diag(el.M)
faces = [(V @ el.Rx_minus, V @ el.Rx_plus), (V @ el.Ry_minus, V @ el.Ry_plus)]
# Volume operator S_d[m, n] = int dphi_m phi_n; face trace maps (q x m) and their weighted transposes.
S = [tensor(np.einsum("qm,qn,q->mn", dphi[d], phi, wv)) for d in (0, 1)]
# Face maps padded with one zero quadrature row (3 -> 4): fp64 GEMMs with inner size 3 are ~10x slower on the GPU.
pad = lambda a: np.vstack((a, np.zeros((1, a.shape[1]))))
F = [(tensor(pad(faces[d][0])), tensor(pad(faces[d][1]))) for d in (0, 1)]
FW = [(tensor(pad(faces[d][0] * wf[:, None]).T), tensor(pad(faces[d][1] * wf[:, None]).T)) for d in (0, 1)]
inv_mass = tensor(1.0 / mass)

vx, vy, w = velocity_grid("polar_gl", n_theta=128, n_r=96)
vel = [tensor(vx), tensor(vy)]
wt = tensor(w)
pos = [(v > 0).to(torch.float64) for v in vel]


def mm(a, b):
    """Small matrix times [k, x, y, node] as explicit sums (fused by torch.compile)."""
    return sum(a[:, k, None, None, None] * b[k] for k in range(a.shape[1]))


def _rhs(u):
    """u: [mode, x, y, node]; upwind DG for f_t + v . grad f = 0."""
    out = None
    for d in (0, 1):
        minus, plus = F[d]
        wminus, wplus = FW[d]
        right = mm(plus, u)                                       # trace at the right face of each cell
        left_next = torch.roll(mm(minus, u), -1, d + 1)           # neighbor's trace at the same face
        flux = vel[d] * torch.where(vel[d] > 0, right, left_next)  # upwind flux at face i+1/2
        term = mm(S[d], u) * vel[d] - mm(wplus, flux) + mm(wminus, torch.roll(flux, 1, d + 1))
        out = term if out is None else out + term
    return out * inv_mass[:, None, None, None]


def _collide(u, decay: float):
    density = torch.einsum("mxyv,v->mxy", u, wt)[..., None]
    return density + decay * (u - density)


rhs = torch.compile(_rhs)
collide = torch.compile(_collide)


def initial(family, params):
    coords = (np.arange(N)[:, None] + nodes[None, :] / 2).ravel() / N   # same points as project_periodic_field
    q = len(nodes)
    phi_t, wv_t = tensor(phi), tensor(wv)
    u = torch.empty(((P + 1) ** 2, N, N, len(vx)), device=device, dtype=torch.float64)
    for start in range(0, len(vx), 1024):
        sl = slice(start, start + 1024)
        g = tensor(initial_ratio(family, params, coords, coords, vx[sl], vy[sl]))           # [node, X, Y]
        g = g.reshape(-1, N, q, N, q).permute(1, 3, 2, 4, 0).reshape(N, N, q * q, -1)        # [x, y, quad, node]
        u[..., sl] = torch.einsum("qm,xyqv,q->mxyv", phi_t, g, wv_t) / tensor(mass)[:, None, None, None]
    return u


def run(name):
    family, params, sigma, _ = CASES[name]
    u = initial(family, params)
    speed = float(np.abs(vx).max() + np.abs(vy).max())
    dt_max = 0.98 * CFL * h / ((2 * P + 1) * speed)
    for decay in (0.5, 0.6):                     # compile warm-up (two decay values), not timed
        collide(rhs(u), decay)
    torch.cuda.synchronize()
    clock, t, steps, densities = time.perf_counter(), 0.0, 0, {}
    for target in TIMES:
        while t < target - 1e-13:
            dt = min(dt_max, target - t)
            decay = math.exp(-sigma * dt / 2)
            base = collide(u, decay)
            first = base + dt * rhs(base)
            second = 0.75 * base + 0.25 * (first + dt * rhs(first))
            u = collide((base + 2 * (second + dt * rhs(second))) / 3, decay)
            t += dt
            steps += 1
        torch.cuda.synchronize()
        pause = time.perf_counter()
        densities[target] = torch.einsum("xyv,v->xy", u[0], wt).cpu().numpy()   # cell averages (mode 0)
        clock += time.perf_counter() - pause
    torch.cuda.synchronize()
    wall = time.perf_counter() - clock
    ref = np.load(f"data/optionC/test_p15/{name}/solution_snapshots.npz")
    errors = {}
    for target, rho in densities.items():
        k = int(np.argmin(np.abs(ref["time"] - target)))
        r = ref["moments"][k, 0]
        errors[target] = float(np.linalg.norm(rho - r) / np.linalg.norm(r - r.mean()))
    print(name, f"wall={wall:.1f} s steps={steps} dt={dt_max:.3e} E_drho(DVM-DG1 vs Fourier DVM, pointwise)={errors}", flush=True)
    return {"wall_clock_s": wall, "steps": steps, "dt": dt_max, "E_drho_vs_fourier_dvm": errors}


if __name__ == "__main__":
    names = sys.argv[1:] or list(CASES)
    out_path = Path("data/optionC/dvm_dg1_timing.json")
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name in names:
        out[name] = run(name)
        out_path.write_text(json.dumps(out, indent=2) + "\n")
