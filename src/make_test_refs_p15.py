#!/usr/bin/env python3
"""DVM references for the final Ex1-3 (T=0.5) with Hermite moments through degree 15 (needed for P15).

all on 50^2: Ex1 mixture sigma=2, Ex2 blob sigma=10, Ex3 ring sigma=8. Polar Gauss-Legendre
velocity grid 128x96, dt=0.002, snapshots every 0.01. Writes data/optionC/test_p15/<name>/.
"""
import sys
from pathlib import Path
from generate_linear_bte_2d_family_dvm import generate, write
CASES = {
    "ex1_mixture": ("mixture", {"a_rho": 0.25, "a_g": 0.15, "w_x": 0.5, "w_y": 0.4, "k": 1, "phi_x": 0.0, "phi_y": 0.0}, 2.0, 50),
    "ex2_blob": ("blob", {"A": 0.5, "w": 0.08, "x_c": [0.5, 0.5]}, 10.0, 50),
    "ex3_ring": ("ring", {"A": 0.5, "r0": 0.25, "w": 0.05, "x_c": [0.5, 0.5]}, 8.0, 50),
}
if __name__ == "__main__":
    name = sys.argv[1]
    family, params, sigma, n = CASES[name]
    velocity = {"kind": "polar_gl", "n_theta": 128, "n_r": 96}
    result = generate(family, params, sigma, n, 16, 0.5, 0.01, dt=0.002, velocity="polar_gl", n_theta=128, n_r=96, moment_order=15)
    write(Path("data/optionC/test_p15") / name, result, family, params, sigma, n, velocity, 0.5, {"moment_order": 15})
    print("done", name, result["moments"].shape, flush=True)
