#!/usr/bin/env python3
"""Batch driver for the Option-C dataset: randomized trajectories of the three IC families plus
the reference solutions of the three experiments. Writes <root>/manifest.json.

The randomized trajectories never reuse the initial-condition parameters and sigma of the experiment
references. The experiment trajectories themselves are added to the training data later
(make_manifest_v2.py / make_manifest_v3.py), as stated in the paper.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FAMILY_GRID = {"mixture": 25, "blob": 50, "ring": 50}

TESTS = {
    "ex1_mixture": ("mixture", {"a_rho": 0.25, "a_g": 0.15, "w_x": 0.5, "w_y": 0.4, "k": 1, "phi_x": 0.0, "phi_y": 0.0}, 2.0),
    "ex2_blob": ("blob", {"A": 0.5, "w": 0.08, "x_c": [0.5, 0.5]}, 10.0),
    "ex3_ring": ("ring", {"A": 0.5, "r0": 0.25, "w": 0.05, "x_c": [0.5, 0.5]}, 1.0),
}


def sample_params(family: str, rng: np.random.Generator) -> dict:
    u = lambda lo, hi: float(rng.uniform(lo, hi))
    if family == "mixture":
        return {"a_rho": u(0.15, 0.3), "a_g": u(0.1, 0.2), "w_x": u(0.3, 0.6), "w_y": u(0.3, 0.6),
                "k": int(rng.integers(1, 3)), "phi_x": u(0, 2 * math.pi), "phi_y": u(0, 2 * math.pi)}
    if family == "blob":
        return {"A": u(0.3, 0.7), "w": u(0.06, 0.10), "x_c": [u(0.3, 0.7), u(0.3, 0.7)]}
    if family == "ring":
        # (0.5 - r0)/w >= 4.18 keeps the periodic minimum-image kink below ~1e-4 * A.
        return {"A": u(0.3, 0.7), "r0": u(0.18, 0.27), "w": u(0.04, 0.055), "x_c": [0.5, 0.5]}
    raise ValueError(family)


def run(job: dict) -> str:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from generate_linear_bte_2d_family_dvm import generate, write
    out = Path(job["path"]).parent
    if (out / "metadata.json").exists():
        return f"skip {job['id']}"
    v = job["velocity"]
    result = generate(job["family"], job["params"], job["sigma"], job["n"], v.get("nv", 0), job["final_time"], job["snapshot_dt"], job["dt"],
                      v["kind"], v.get("n_theta", 0), v.get("n_r", 0))
    write(out, result, job["family"], job["params"], job["sigma"], job["n"], v, job["final_time"], {"id": job["id"], "split": job["split"]})
    return f"done {job['id']} min_rho={result['moments'][:, 0].min():.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/optionC"))
    parser.add_argument("--per-family", type=int, default=16)
    parser.add_argument("--val-per-family", type=int, default=3)
    parser.add_argument("--sigma-min", type=float, default=0.5)
    parser.add_argument("--sigma-max", type=float, default=20.0)
    parser.add_argument("--velocity", choices=("polar_gl", "polar", "gh"), default="polar_gl")
    parser.add_argument("--nv", type=int, default=16, help="GH nodes per axis (--velocity gh)")
    parser.add_argument("--n-theta", type=int, default=128)
    parser.add_argument("--n-r", type=int, default=96)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--train-final-time", type=float, default=0.5)
    parser.add_argument("--train-snapshot-dt", type=float, default=0.02)
    parser.add_argument("--test-final-time", type=float, default=1.0)
    parser.add_argument("--test-snapshot-dt", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=20261107)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    velocity = {"kind": "gh", "nv": args.nv} if args.velocity == "gh" else {"kind": args.velocity, "n_theta": args.n_theta, "n_r": args.n_r}
    jobs = []
    for family in ("mixture", "blob", "ring"):
        val = set(rng.choice(args.per_family, size=args.val_per_family, replace=False).tolist())
        for j in range(args.per_family):
            sigma = float(10 ** rng.uniform(math.log10(args.sigma_min), math.log10(args.sigma_max)))
            ident = f"{family}_{j:02d}"
            jobs.append({"id": ident, "family": family, "params": sample_params(family, rng), "sigma": sigma,
                         "split": "val" if j in val else "train", "n": FAMILY_GRID[family], "velocity": velocity, "dt": args.dt,
                         "final_time": args.train_final_time, "snapshot_dt": args.train_snapshot_dt,
                         "path": str(args.root / "train" / ident / "solution_snapshots.npz")})
    for ident, (family, params, sigma) in TESTS.items():
        jobs.append({"id": ident, "family": family, "params": params, "sigma": sigma, "split": "test",
                     "n": FAMILY_GRID[family], "velocity": velocity, "dt": args.dt,
                     "final_time": args.test_final_time, "snapshot_dt": args.test_snapshot_dt,
                     "path": str(args.root / "test" / ident / "solution_snapshots.npz")})
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "manifest.json").write_text(json.dumps({"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "trajectories": jobs}, indent=2) + "\n")
    with ProcessPoolExecutor(args.workers) as pool:
        for message in pool.map(run, jobs):
            print(message, flush=True)


if __name__ == "__main__":
    main()
