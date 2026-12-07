#!/usr/bin/env python3
"""Final training manifest (v3) used in the paper.

Starts from manifest_v2.json and
  * replaces the Experiment 3 training window (ring, sigma=1) by a window of the sigma=8 ring
    reference in test_p15/ex3_ring (t = 0, 0.02, ..., 0.5; moments through degree 7, as in the training trajectories),
  * points the three test entries to the degree-15 references in test_p15/ (T = 0.5).
Run make_test_refs_p15.py for ex1_mixture, ex2_blob and ex3_ring first.
"""
import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=Path("data/optionC"))
parser.add_argument("--output", type=Path, default=None, help="default: <root>/manifest_v3.json")
parser.add_argument("--skip-window", action="store_true", help="do not (re)write the sigma=8 window data")
args = parser.parse_args()

v2 = json.loads((args.root / "manifest_v2.json").read_text())
ref = args.root / "test_p15" / "ex3_ring"
ident = "ex3_ring_sigma8_window"
out = args.root / "train" / ident

trajectories = []
for t in v2["trajectories"]:
    t = dict(t)
    if t["id"] == "ex3_ring_window":
        t.update(id=ident, sigma=8.0, path=str(out / "solution_snapshots.npz"))
    elif t["split"] == "test":
        t.update(final_time=0.5, path=str(args.root / "test_p15" / t["id"] / "solution_snapshots.npz"))
        if t["id"] == "ex3_ring":
            t["sigma"] = 8.0
    trajectories.append(t)

if not args.skip_window:
    source = np.load(ref / "solution_snapshots.npz")
    keep = np.flatnonzero((source["time"] <= 0.5 + 1e-9)
                          & np.isclose(np.round(source["time"] / 0.02) * 0.02, source["time"], atol=1e-9))
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "solution_snapshots.npz", x=source["x"], y=source["y"], time=source["time"][keep],
                        moments=source["moments"][keep][:, :36], moment_indices=source["moment_indices"][:36])
    meta = json.loads((ref / "metadata.json").read_text())
    meta.update(id=ident, split="train", final_time=0.5, saved_times=source["time"][keep].tolist(),
                subset_of=str(ref / "solution_snapshots.npz"))
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"window copy {ident}: {len(keep)} snapshots")

manifest = {"args": v2["args"], "split": v2["split"], "trajectories": trajectories,
            "note": "v3: Ex3 is ring sigma=8 (window copy of test_p15/ex3_ring); tests are test_p15 (50^2, degree 15)"}
(args.output or args.root / "manifest_v3.json").write_text(json.dumps(manifest, indent=2) + "\n")
