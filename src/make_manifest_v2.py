#!/usr/bin/env python3
"""Option-C v2 dataset: all trajectories enter training (split by sample, not by trajectory).

Starts from data/optionC/manifest.json (16 mixture, 16 blob, 16 ring + 3 test references) and
  * adds --extra-mixture mixture trajectories from an independent RNG stream (existing blob/ring
    parameters are unchanged),
  * adds the three experiment trajectories restricted to the training window t = 0, 0.02, ..., 0.5
    (exact subsets of the test references, which use the same DVM time step),
and writes data/optionC/manifest_v2.json with every trajectory labelled "train".
"""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from generate_family_dataset import run, sample_params

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=Path("data/optionC"))
parser.add_argument("--extra-mixture", type=int, default=16)
parser.add_argument("--seed", type=int, default=20261108)
parser.add_argument("--workers", type=int, default=16)
args = parser.parse_args()

base = json.loads((args.root / "manifest.json").read_text())
trajectories = [dict(t) for t in base["trajectories"] if t["split"] in ("train", "val")]
template = next(t for t in trajectories if t["family"] == "mixture")
rng = np.random.default_rng(args.seed)
start = sum(t["family"] == "mixture" for t in trajectories)
jobs = []
for j in range(start, start + args.extra_mixture):
    sigma = float(10 ** rng.uniform(math.log10(0.5), math.log10(20.0)))
    ident = f"mixture_{j:02d}"
    jobs.append({**template, "id": ident, "params": sample_params("mixture", rng), "sigma": sigma, "split": "train",
                 "path": str(args.root / "train" / ident / "solution_snapshots.npz")})
with ProcessPoolExecutor(args.workers) as pool:
    for message in pool.map(run, jobs):
        print(message, flush=True)
trajectories += jobs

for t in base["trajectories"]:
    if t["split"] != "test":
        continue
    source = np.load(t["path"])
    keep = np.flatnonzero((source["time"] <= 0.5 + 1e-9) & np.isclose(np.round(source["time"] / 0.02) * 0.02, source["time"], atol=1e-9))
    ident = t["id"] + "_window"
    out = args.root / "train" / ident
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "solution_snapshots.npz", x=source["x"], y=source["y"], time=source["time"][keep],
                        moments=source["moments"][keep], moment_indices=source["moment_indices"])
    meta = json.loads((Path(t["path"]).parent / "metadata.json").read_text())
    meta.update(id=ident, split="train", final_time=0.5, saved_times=source["time"][keep].tolist(), subset_of=t["path"])
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    trajectories.append({**t, "id": ident, "split": "train", "final_time": 0.5, "snapshot_dt": 0.02, "path": str(out / "solution_snapshots.npz")})
    print(f"window copy {ident}: {len(keep)} snapshots, t={source['time'][keep][0]:g}..{source['time'][keep][-1]:g}")

for t in trajectories:
    t["split"] = "train"
tests = [t for t in base["trajectories"] if t["split"] == "test"]
(args.root / "manifest_v2.json").write_text(json.dumps({"args": vars(args) | {"root": str(args.root)}, "split": "by sample",
                                                       "trajectories": trajectories + tests}, indent=2) + "\n")
counts = {f: sum(t["family"] == f for t in trajectories) for f in ("mixture", "blob", "ring")}
print("training trajectories:", len(trajectories), counts)
