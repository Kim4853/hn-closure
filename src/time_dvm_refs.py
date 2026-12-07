#!/usr/bin/env python3
"""Wall-clock time of the DVM reference to T=0.5 for Ex1-3 (50^2, polar 128x96, dt=0.002), one at a time.

Only the moments through degree 3 are projected, at t=0.1,...,0.5. Writes data/optionC/dvm_timing.json."""
import json, time
from generate_linear_bte_2d_family_dvm import generate
from make_test_refs_p15 import CASES
out = {}
for name, (family, params, sigma, n) in CASES.items():
    start = time.perf_counter()
    generate(family, params, sigma, n, 16, 0.5, 0.1, dt=0.002, velocity="polar_gl", n_theta=128, n_r=96, moment_order=3)
    out[name] = time.perf_counter() - start
    print(name, f"{out[name]:.1f} s", flush=True)
open("data/optionC/dvm_timing.json", "w").write(json.dumps(out, indent=2) + "\n")
