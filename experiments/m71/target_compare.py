#!/usr/bin/env python
"""The target runs side by side.

    target_compare.py

For each run of the target that exists (the first run, and the reruns with
one history per group and 50 x 50, with 20 and with 10 sweeps, at image
padding 0 and 4): the
pre-specified criteria against the colour-law truth and the capped truth
(standard errors over 32 x 32 blocks), the count ratio by magnitude, coverage
by tile colour, and, as a labelled post-hoc sensitivity analysis, flux
coverage against the truth with the target's local zero point
(local_zero_point.py). Reads results/analysis/real/summary_<name>_<truth>.pt
written by real_eval.py and the runs themselves.
"""

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402

cluster.use(os.path.dirname(os.path.abspath(__file__)))  # an M71 script
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import coverage_by_colour as cc  # noqa: E402
from messier_shared import evaluate as ev  # noqa: E402
import local_zero_point as lz  # noqa: E402
from messier_shared import score_runs as me  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "results", "analysis", "real")
RUNS = (
    (
        "first run: 25 x 100, 10 sweeps, random, image padding 4",
        "new_real_target_S40_t16_i4_l8_s0",
        "target_final",
    ),  # fmt: skip
    (
        "50 x 50, 20 sweeps, per group, image padding 0",
        "new_real_target_S40H_t16_i0_l8_k50m50_s20_s0",
        "target_i0_k50m50_s20",
    ),  # fmt: skip
    (
        "50 x 50, 20 sweeps, per group, image padding 4",
        "new_real_target_S40H_t16_i4_l8_k50m50_s20_s0",
        "target_i4_k50m50_s20",
    ),  # fmt: skip
    (
        "50 x 50, 10 sweeps, per group, image padding 0",
        "new_real_target_S40H_t16_i0_l8_k50m50_s0",
        "target_i0_k50m50",
    ),
    (
        "50 x 50, 10 sweeps, per group, image padding 4",
        "new_real_target_S40H_t16_i4_l8_k50m50_s0",
        "target_i4_k50m50",
    ),
)


def pair(v):
    return f"{float(v[0]):.3f} ({float(v[1]):.3f})"


def main():
    torch.set_num_threads(4)
    with open(os.path.join(REAL, "local_zero_point.json")) as f:
        factor = json.load(f)["target"]["scale"]
    for label, run, name in RUNS:
        if not os.path.exists(os.path.join(me.RUNS, run + ".pt")):
            print(f"== {label}: not run")
            continue
        o, d = me.load(run)
        d = lz.rescaled(d, factor)
        print(f"== {label}\n   {o['seconds'] / 3600:.2f} h, peak {o['peak_memory_gb']:.1f} GB, tempering steps {[x['num_iters'] for x in o['diagnostics']]}")  # fmt: skip
        for truth in ("law", "capped", "local"):
            gen = torch.Generator().manual_seed(0)
            c = me.criteria(me.block_sums(me.with_truth(o, d, truth), gen))
            note = "  [post hoc: truth x %.4f]" % factor if truth == "local" else ""
            print(f"   truth {truth:6s}: {me.line(c)}{note}")  # fmt: skip
        path = os.path.join(REAL, f"summary_{name}_law.pt")
        if os.path.exists(path):
            S = torch.load(path, map_location="cpu", weights_only=False)
            print("   count ratio by magnitude 13-18, 18-19, ..., 23-24: " + " ".join(f"{x:.2f}" for x in S["mag"][0].tolist()))  # fmt: skip
            print(f"   count bias per 8 x 8 region {pair(S['count8_all_bias'])}; count cov50 {pair(S['count8_all_cov50'])}; flux cov50 {pair(S['flux8_all_cov50'])}; precision {pair(S['precision_all'])}; recall {pair(S['recall_all'])}")  # fmt: skip
            print("   posterior / true by distance to a tile boundary (0-1, 1-2, 2-4, 4-6, 6-8 px): " + " ".join(f"{x:.2f}" for x in S["boundary_all"][0].tolist()[:5]))  # fmt: skip
        for truth in ("law", "local"):
            t = cc.tables(ev.drop_masked(me.with_truth(o, d, truth)))
            cov = [float(((t["flux"][t["col"] == k] > 0.05) & (t["flux"][t["col"] == k] < 0.95)).double().mean()) for k in range(4)]  # fmt: skip
            cnt = [float(((t["count"][t["col"] == k] > 0.05) & (t["count"][t["col"] == k] < 0.95)).double().mean()) for k in range(4)]  # fmt: skip
            nd = [
                t["distinct"][t["col16"] == k].double().mean().item() for k in range(4)
            ]
            print(f"   truth {truth:6s} by tile colour (first to last): flux cov90 " + " ".join(f"{x:.3f}" for x in cov) + " | count cov90 " + " ".join(f"{x:.3f}" for x in cnt) + f" | mean flux rank {float(t['flux'].mean()):.3f} | distinct draws " + " ".join(f"{x:.0f}" for x in nd))  # fmt: skip


if __name__ == "__main__":
    main()
