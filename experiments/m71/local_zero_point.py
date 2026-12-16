#!/usr/bin/env python
"""Sensitivity analysis: the truth with a zero point fitted in each region.

The conversion from the Hubble catalog to SDSS r (truth.py) has one intercept
for the whole frame, fitted outside the target. Isolated stars measured on
the image show that it does not transfer exactly: on the target they are
about 1.7% brighter than the converted catalog. Here the intercept is
re-fitted per region and the real runs are scored against the rescaled truth
("local"), next to the pre-specified truth ("law").

What this is and is not:
  - It changes only the reference catalog: one number per region. The pixel
    model, the prior, the sampler and the posterior catalogs are untouched.
  - The number comes from the pixels and the catalog (gap_study.fit_stars),
    never from the posterior catalogs.
  - On the target it uses the target's own truth and was thought of after the
    target run: a post-hoc sensitivity analysis, not a primary result.
  - After it, the flux comparison cannot see an error common to all stars of
    a region (such as a wrong PSF normalisation there): it tests relative
    fluxes and interval widths, not the absolute scale.

Rule (fixed before scoring): stars at least 10 times brighter than all other
catalog light within 3 pixels (the gap study's default), converted magnitude
14 to 19, not saturated; scale = median of fitted / catalog flux. Other
choices are printed to show how much the scale depends on them.

    local_zero_point.py

Writes results/analysis/real/local_zero_point.json.
"""

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402

cluster.use(os.path.dirname(os.path.abspath(__file__)))  # an M71 script
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import coverage_by_colour as cc  # noqa: E402
from messier_shared import evaluate as ev  # noqa: E402
import gap_study as gs  # noqa: E402
from messier_shared import score_runs as me  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "analysis", "real", "local_zero_point.json")
from messier_shared.study import FIRST_OFFICIAL as CONFIG  # noqa: E402

REGIONS = ("dense", "sparse", "target")
MIN_ISO, MAG_LO, MAG_HI = 10.0, 14.0, 19.0


def scale(stars, lo=MAG_LO, hi=MAG_HI, how="median", reps=4000):
    """Fitted / catalog flux of the stars with lo <= magnitude < hi: the
    estimate, its bootstrap standard error (over stars) and the number."""
    a = np.array([s["alpha"] for s in stars if lo <= s["mag"] < hi])
    f = np.median if how == "median" else np.mean
    rng = np.random.default_rng(0)
    bs = [f(a[rng.integers(0, len(a), len(a))]) for _ in range(reps)]
    return float(f(a)), float(np.std(bs)), len(a)


def rescaled(d, factor):
    """The dataset with a truth version "local": the law's fluxes times factor."""
    t = d["truths"]["law"]
    return dict(d, truths=dict(d["truths"], local=dict(t, flux=t["flux"] * factor)))


def detail(o, d, name):
    """Flux coverage by colour group and brightness, and the mean rank."""
    x = ev.drop_masked(me.with_truth(o, d, name))
    t = cc.tables(x)
    u, c = t["flux"], t["col"]
    H, W = x["shape"]
    nh, nw = H // 8, W // 8
    use = x["valid"][: nh * 8, : nw * 8].double().reshape(nh, 8, nw, 8).mean((1, 3)).reshape(-1) >= 0.5  # fmt: skip
    tr = ev.unit_tables(x, 8)["flux"][1][use]

    def cov(m, level=0.9):
        return float(((u[m] > (1 - level) / 2) & (u[m] < (1 + level) / 2)).double().mean()), int(m.sum())  # fmt: skip

    every = torch.ones_like(c, dtype=torch.bool)
    out = {"mean rank": float(u.mean()), "cov50": cov(every, 0.5)[0], "cov90": cov(every)[0]}  # fmt: skip
    out["cov90 first two colours"] = cov(c < 2)
    out["cov90 last two colours"] = cov(c >= 2)
    for lo, hi in ((0, 1), (1, 10), (10, 100), (100, float("inf"))):
        out[f"cov90 last two colours, true flux {lo}-{hi}"] = cov((c >= 2) & (tr >= lo) & (tr < hi))  # fmt: skip
        m = (c >= 2) & (tr >= lo) & (tr < hi)
        out[f"mean rank last two colours, true flux {lo}-{hi}"] = float(u[m].mean()) if m.any() else float("nan")  # fmt: skip
    return out


def fmt(v):
    return f"{v[0]:.3f} (n {v[1]})" if isinstance(v, tuple) else f"{v:.3f}"


def main():
    torch.set_num_threads(4)
    report = {"rule": dict(min_iso=MIN_ISO, mag=[MAG_LO, MAG_HI], estimator="median")}
    for reg in REGIONS:
        run = f"new_real_{reg}_{CONFIG}_s0"
        o, d = me.load(run)
        stars = gs.fit_stars(d, min_iso=MIN_ISO)
        f, se, n = scale(stars)
        print(f"== {reg}: zero point from {n} isolated stars: fitted / catalog flux {f:.4f} ({se:.4f}) = {-2.5 * np.log10(f):+.4f} mag")  # fmt: skip
        alt = {}
        loose = gs.fit_stars(d, min_iso=4.0)
        for lab, st, kw in (
            ("mean, same stars", stars, dict(how="mean")),
            ("median, magnitude 14-17", stars, dict(hi=17.0)),
            ("median, magnitude 17-19", stars, dict(lo=17.0)),
            ("median, isolation 4", loose, {}),
            ("median, isolation 4, magnitude 14-20.5", loose, dict(hi=20.5)),
        ):
            alt[lab] = scale(st, **kw)
            print(f"     other choices: {lab:40s} {alt[lab][0]:.4f} ({alt[lab][1]:.4f}), {alt[lab][2]} stars")  # fmt: skip
        d2 = rescaled(d, f)
        res = {}
        for name in ("law", "local"):
            gen = torch.Generator().manual_seed(0)
            c = me.criteria(me.block_sums(me.with_truth(o, d2, name), gen))
            res[name] = dict(criteria={k: v for k, v in c.items()}, detail=detail(o, d2, name))  # fmt: skip
            print(f"   truth {name:6s} ({c['blocks']} blocks): {me.line(c)} | flux ratio {c['flux_ratio'][0]:.4f} ({c['flux_ratio'][1]:.4f})")  # fmt: skip
        for k in res["law"]["detail"]:
            a, b = res["law"]["detail"][k], res["local"]["detail"][k]
            print(f"     flux, {k:52s} law {fmt(a):16s} local {fmt(b)}")
        report[reg] = dict(scale=f, scale_se=se, stars=n, other=alt, scores=res)
    with open(OUT, "w") as fh:
        json.dump(report, fh, indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
