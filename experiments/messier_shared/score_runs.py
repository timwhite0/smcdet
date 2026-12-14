#!/usr/bin/env python
"""Primary criteria of the misspecification study, with block-bootstrap
standard errors.

For a run and a choice of truth, everything is put in SDSS r nanomaggies and
summed over 32-pixel blocks (the resampling unit):

  count ratio   posterior mean number of sources with 19 <= r < 23 / truth
  count8 cov    fraction of 8 x 8 cells whose 90% interval for the count holds
                the truth (randomised ranks, as in evaluate.py)
  flux8 cov     the same for the total flux in the cell
  prec - rec    precision minus recall of matched sources (0.5 px, 0.5 mag)

Cells with fewer than half their pixels valid are left out of the coverages.
Sources on masked pixels are dropped on both sides, as in evaluate.py.

    score_runs.py RUN [RUN ...] [--truth law capped perturbed old]

where RUN is a file name in results/runs/ (without .pt); several
runs are pooled (their blocks are concatenated).
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared import evaluate as ev  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402


def __getattr__(name):
    """RUNS: the cluster's folder of sampler runs (see cluster.py)."""
    if name == "RUNS":
        return cluster.results("runs")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


BLOCK = 32
MAG_LO, MAG_HI = 19.0, 23.0
KEYS = ("cells", "cov_count", "cov_flux", "est", "true", "em", "et", "tm", "tt", "flux_est", "flux_true")  # fmt: skip


def within(d, rect):
    """The dataset's mask with everything outside a frame rectangle masked
    too, so that scoring is confined to the rectangle (which must lie in the
    image) while the tile grid stays the run's."""
    r0, r1, c0, c1 = d["rect"]
    a0, a1, b0, b1 = rect
    assert r0 <= a0 < a1 <= r1 and c0 <= b0 < b1 <= c1, (rect, d["rect"])
    valid = torch.zeros_like(d["valid"].cpu())
    valid[a0 - r0 : a1 - r0, b0 - c0 : b1 - c0] = True
    return valid & d["valid"].cpu()


def with_truth(o, d, name, rect=None):
    """The run in r nanomaggies with the chosen truth (objects of inference:
    at least the prior's flux limit, not saturated). With rect (frame rows
    and columns), scored inside that rectangle only."""
    t = d["truths"][name]
    keep = rd.truth_keep(d, t)
    return dict(
        o,
        fluxes=o["fluxes"].cpu() * d["flux_to_r"],
        locs=o["locs"].cpu(),
        cat=o["cat"].cpu(),
        true_locs=torch.as_tensor(t["locs"][keep], dtype=torch.float32),
        true_fluxes=torch.as_tensor(t["flux"][keep], dtype=torch.float32),
        valid=d["valid"].cpu() if rect is None else within(d, rect),
    )


def block_sums(o, gen, block=BLOCK, num_match=50):
    """Per-block sums [nblocks] of everything the criteria need."""
    o = ev.drop_masked(o)
    H, W = o["shape"]
    P = o["num_catalogs"]
    nbh, nbw = -(-H // block), -(-W // block)
    nb = nbh * nbw

    def bid(locs):
        return (locs[:, 0] // block).long() * nbw + (locs[:, 1] // block).long()

    out = {k: torch.zeros(nb, dtype=torch.float64) for k in KEYS}
    # coverage of 8 x 8 cells
    t = ev.unit_tables(o, 8)
    mult = ev.multiplicity(o["config"], (H, W), 8)
    nh, nw = H // 8, W // 8
    frac = o["valid"][: nh * 8, : nw * 8].double().reshape(nh, 8, nw, 8).mean((1, 3)).reshape(-1)  # fmt: skip
    use = frac >= 0.5
    ci, cj = torch.arange(nh * nw) // nw, torch.arange(nh * nw) % nw
    cb = (ci * 8 // block) * nbw + cj * 8 // block
    out["cells"].index_add_(0, cb[use], torch.ones(int(use.sum()), dtype=torch.float64))
    for q in ("count", "flux"):
        draws, tr = t[q]
        u = ev.pit(draws, tr, gen, mult)
        cov = ((u >= 0.05) & (u <= 0.95)).double()
        out["cov_" + q].index_add_(0, cb[use], cov[use])
        if q == "flux":
            out["flux_est"].index_add_(0, cb[use], draws.mean(0)[use])
            out["flux_true"].index_add_(0, cb[use], tr[use])
    # counts at 19 <= r < 23
    m, tm = ev.inside(o["locs"], (H, W)), ev.inside(o["true_locs"], (H, W))
    em, tmag = ev.mags(o["fluxes"]), ev.mags(o["true_fluxes"])
    e = m & (em >= MAG_LO) & (em < MAG_HI)
    out["est"].index_add_(0, bid(o["locs"][e]), torch.full((int(e.sum()),), 1.0 / P, dtype=torch.float64))  # fmt: skip
    tt = tm & (tmag >= MAG_LO) & (tmag < MAG_HI)
    out["true"].index_add_(0, bid(o["true_locs"][tt]), torch.ones(int(tt.sum()), dtype=torch.float64))  # fmt: skip
    # matching on a subset of catalogs
    order = torch.argsort(o["cat"].long(), stable=True)
    cats, counts = torch.unique_consecutive(o["cat"][order].long(), return_counts=True)
    starts = dict(zip(cats.tolist(), (counts.cumsum(0) - counts).tolist()))
    sizes = dict(zip(cats.tolist(), counts.tolist()))
    pick = torch.randperm(P, generator=gen)[:num_match].tolist()
    one = 1.0 / len(pick)
    for c in pick:
        rows = order[starts[c] : starts[c] + sizes[c]] if c in starts else order[:0]
        el, emg = o["locs"][rows], em[rows]
        a, b = ev.match(o["true_locs"], tmag, el, emg)
        ein = ev.inside(el, (H, W))
        for key, locs, sel in (("et", el, ein), ("em", el, ein & b), ("tt", o["true_locs"], tm), ("tm", o["true_locs"], tm & a)):  # fmt: skip
            out[key].index_add_(0, bid(locs[sel]), torch.full((int(sel.sum()),), one, dtype=torch.float64))  # fmt: skip
    return out


def criteria(sums, reps=2000, seed=0):
    """Estimates and block-bootstrap standard errors from per-block sums
    (dict of [nblocks] tensors, possibly pooled over runs)."""
    S = {k: v.numpy() for k, v in sums.items()}
    n = len(S["cells"])
    idx = np.random.default_rng(seed).integers(0, n, (reps, n))

    def stat(f):
        est = f({k: v.sum() for k, v in S.items()})
        bs = np.array([f({k: v[i].sum() for k, v in S.items()}) for i in idx])
        return float(est), float(np.nanstd(bs))

    return dict(
        count_ratio=stat(lambda s: s["est"] / s["true"]),
        count8_cov90=stat(lambda s: s["cov_count"] / s["cells"]),
        flux8_cov90=stat(lambda s: s["cov_flux"] / s["cells"]),
        precision=stat(lambda s: s["em"] / s["et"]),
        recall=stat(lambda s: s["tm"] / s["tt"]),
        precision_minus_recall=stat(lambda s: s["em"] / s["et"] - s["tm"] / s["tt"]),
        flux_ratio=stat(lambda s: s["flux_est"] / s["flux_true"]),
        blocks=n,
        cells=float(S["cells"].sum()),
    )


def load(run):
    o = torch.load(
        cluster.results("runs", run + ".pt"),
        map_location="cpu",
        weights_only=False,
    )
    d = torch.load(os.path.join(rd.OUT, o["dataset"] + ".pt"), map_location="cpu", weights_only=False)  # fmt: skip
    return o, d


def pooled(runs, truth_name, seed=0, rect=None):
    """Per-block sums pooled over runs. Runs of the same dataset (sampler
    seeds) are averaged block by block; different datasets are concatenated."""
    gen = torch.Generator().manual_seed(seed)
    by_data = {}
    for r in runs:
        o, d = load(r)
        by_data.setdefault(o["dataset"], []).append(block_sums(with_truth(o, d, truth_name, rect), gen))  # fmt: skip
    parts = [{k: torch.stack([s[k] for s in v]).mean(0) for k in KEYS} for v in by_data.values()]  # fmt: skip
    return {k: torch.cat([p[k] for p in parts]) for k in KEYS}


def line(c):
    f = lambda k: f"{c[k][0]:.3f} ({c[k][1]:.3f})"  # noqa: E731
    return f"count ratio 19-23 {f('count_ratio')} | count8 cov90 {f('count8_cov90')} | flux8 cov90 {f('flux8_cov90')} | prec-rec {c['precision_minus_recall'][0]:+.3f} ({c['precision_minus_recall'][1]:.3f}) [p {c['precision'][0]:.3f}, r {c['recall'][0]:.3f}] | flux ratio {f('flux_ratio')}"  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--truth", nargs="+", default=["law"])
    args = ap.parse_args()
    for t in args.truth:
        c = criteria(pooled(args.runs, t))
        print(f"truth {t:9s} ({c['blocks']} blocks, {c['cells']:.0f} cells): {line(c)}")


if __name__ == "__main__":
    main()
