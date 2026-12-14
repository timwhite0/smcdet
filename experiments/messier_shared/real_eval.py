#!/usr/bin/env python
"""Manuscript figures and a report for runs on real regions (run_sampler.py).

    real_eval.py RUN [RUN ...] --name NAME [--truth law] [--block 32]

RUN names a file of results/runs (without .pt). A real region is one
image, so standard errors resample its 32 x 32 blocks (evaluate.block_metrics)
rather than images; with several runs their blocks are pooled (different
regions) and the figures describe them together. Writes
results/figures/real/ms_NAME_{counts,coverage,matching,magbins}.png, a
detection map per run and results/analysis/real/summary_NAME.pt.

Blocks of one region are not independent (light and tiles cross them), and
they differ systematically across the region: the standard errors describe
variation over patches of this field, and are themselves rough.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from messier_shared import cluster  # noqa: E402
from messier_shared import evaluate as ev  # noqa: E402
from messier_shared import score_runs as me  # noqa: E402

HERE = cluster.root()  # the cluster's folder (run from it, or set SMCDET_CLUSTER)
OUT = os.path.join(HERE, "results", "analysis", "real")
FIGS = os.path.join(HERE, "results", "figures", "real")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--name", required=True)
    ap.add_argument("--truth", default="law")
    ap.add_argument("--block", type=int, default=me.BLOCK)
    ap.add_argument("--no-maps", action="store_true")
    ap.add_argument(
        "--rect",
        type=int,
        nargs=4,
        help="score inside these frame rows and columns only (r0 r1 c0 c1)",
    )
    args = ap.parse_args()
    torch.set_num_threads(4)
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    gen = torch.Generator().manual_seed(0)
    blocks, seconds = [], []
    for run in args.runs:
        o, d = me.load(run)
        o = me.with_truth(o, d, args.truth, args.rect)
        b = ev.block_metrics(o, gen, block=args.block)
        blocks += b
        seconds.append(o["seconds"])
        print(f"{run}: {tuple(o['shape'])}, {len(b)} blocks, {o['seconds']:.0f} s, peak {o['peak_memory_gb']:.1f} GB, largest cap-hit {b[0]['cap_hit']:.4f}, {b[0]['iters']} tempering steps")  # fmt: skip
        if not args.no_maps:
            o["index"] = 0
            ev.detection_map(o, os.path.join(FIGS, f"map_{run}.png"))
    S = ev.summarize(blocks, gen)
    S["num_blocks"], S["runs"], S["run_seconds"] = len(blocks), args.runs, seconds
    torch.save(S, os.path.join(OUT, f"summary_{args.name}.pt"))
    ev.manuscript_figures(S, os.path.join(FIGS, f"ms_{args.name}"), size=8)
    print(f"=== {args.name}: {len(blocks)} blocks of {args.block} px (standard errors over blocks)")  # fmt: skip
    ev.report(args.name, S)
    # the same headline criteria as the misspecification study
    c = me.criteria(me.pooled(args.runs, args.truth, rect=args.rect))
    print("criteria:", me.line(c))


if __name__ == "__main__":
    main()
