#!/usr/bin/env python3
"""Print DG metrics for one or more DG output dirs: density-fluctuation rel L2 and moment-group maxima."""
import json, sys
for d in sys.argv[1:]:
    try:
        m = json.load(open(d.rstrip("/") + "/metrics.json"))
    except Exception as e:
        print(d, "->", e); continue
    print(d)
    for t, e in m["times"].items():
        if t == "0": continue
        r = e["relative_l2"]
        print(f"   t={t} fluct={e['density_perturbation_relative_l2']:.4f} m1={max(r['m10'],r['m01']):.3f} m2={max(r['m20'],r['m11'],r['m02']):.3f} "
              f"m3={max(r['m30'],r['m21'],r['m12'],r['m03']):.3f} step={e['step']} speed={max(e.get('speeds',[0])):.2f}")
