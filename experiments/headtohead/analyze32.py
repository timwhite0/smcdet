#!/usr/bin/env python
"""Analysis of the 32x32 scaling study (config32.yaml).

Real regions (vs the reference R):
  - Per run (method m, region i, seed s): distances to R pooled over seeds != s
    (as in analyze.py), with 16 tiles instead of 4 quadrants and seams at every
    interior tile boundary. Runs are thinned to 10,000 particles. R's own score
    is the noise floor; max_ratio = max over distances of method / R (pass <= 2).
  - Bias test: the method's seeds pooled vs R's seeds pooled, compared with R20
    pooled vs R pooled (both thinned to the same size).
  - Per-tile map L1, grouped by checkerboard color (processing order).
  - Distinct detected catalogs per tile (diversity), and algorithmic cost.
Synthetic images: SBC ranks and coverage for count and total flux.

Usage: analyze32.py [--gate]   (--gate: reference validation only)
"""

import os
import sys

import numpy as np
import torch

os.environ.setdefault("H2H_CONFIG", "config32.yaml")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from analyze import tv, w1  # noqa: E402
from common import load_config, load_params  # noqa: E402

from smcdet.checkerboard import checkerboard_color  # noqa: E402

MAG_BINS = torch.tensor([16.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0])
DIST = [
    "count_tv",
    "tile_tv",
    "seam_tv",
    "flux_w1",
    "map_l1_seam",
    "map_l1_inner",
    "mag_l1",
]
N_SCORE = 10000


def load(cfg, method, image, seed):
    f = os.path.join(cfg.paths.results, method, f"{image}_seed{seed}.pt")
    return torch.load(f) if os.path.exists(f) else None


def thin(run, n, gen):
    if run["num_particles"] <= n:
        return run
    keep = torch.randperm(run["num_particles"], generator=gen)[:n]
    pos = torch.full((run["num_particles"],), -1, dtype=torch.long)
    pos[keep] = torch.arange(n)
    new = pos[run["particle"].long()]
    m = new >= 0
    return dict(
        particle=new[m], locs=run["locs"][m], fluxes=run["fluxes"][m], num_particles=n
    )


def pool(runs):
    parts, off = [], 0
    for r in runs:
        parts.append(r["particle"].long() + off)
        off += r["num_particles"]
    return dict(
        particle=torch.cat(parts),
        locs=torch.cat([r["locs"] for r in runs]),
        fluxes=torch.cat([r["fluxes"] for r in runs]),
        num_particles=off,
    )


class Post:
    """Summaries of detected sources for a grid of tiles."""

    def __init__(self, run, rd, td):
        self.N = run["num_particles"]
        p = run["particle"].long()
        loc, flux = run["locs"], run["fluxes"]
        self.count = torch.bincount(p, minlength=self.N)
        self.total_flux = torch.zeros(self.N).index_add_(0, p, flux.float())
        n = rd // td
        ti = (loc[:, 0] // td).long().clamp(0, n - 1)
        tj = (loc[:, 1] // td).long().clamp(0, n - 1)
        self.tile_counts = {}
        for i in range(n):
            for j in range(n):
                m = (ti == i) & (tj == j)
                self.tile_counts[(i, j)] = torch.bincount(p[m], minlength=self.N)
        seams = torch.arange(td, rd, td).float()
        dh = (loc[:, 0, None] - seams).abs().min(-1).values
        dw = (loc[:, 1, None] - seams).abs().min(-1).values
        near = (dh < 2) | (dw < 2)
        self.seam_count = torch.bincount(p[near], minlength=self.N)
        ph = loc[:, 0].floor().long().clamp(0, rd - 1)
        pw = loc[:, 1].floor().long().clamp(0, rd - 1)
        self.map = torch.zeros(rd, rd)
        self.map.index_put_((ph, pw), torch.ones(len(p)), accumulate=True)
        self.map /= self.N
        mags = 22.5 - 2.5 * torch.log10(flux)
        nb = len(MAG_BINS) + 1
        self.mag_hist = (
            torch.bincount(torch.bucketize(mags, MAG_BINS), minlength=nb) / self.N
        )
        # distinct detected catalogs per tile
        self.distinct = {}
        key = torch.stack([loc[:, 0], loc[:, 1], flux], -1)
        for i, j in self.tile_counts:
            m = (ti == i) & (tj == j)
            cats = {}
            for pp, kk in zip(p[m].tolist(), key[m].tolist()):
                cats.setdefault(pp, []).append(tuple(kk))
            empty = int((self.tile_counts[(i, j)] == 0).any())
            self.distinct[(i, j)] = (
                len({tuple(sorted(v)) for v in cats.values()}) + empty
            )


def seam_mask(rd, td):
    idx = torch.arange(rd) + 0.5
    seams = torch.arange(td, rd, td).float()
    near = (idx[:, None] - seams).abs().min(-1).values < 2
    return near[:, None] | near[None, :]


def distances(x, ref, smask):
    return dict(
        count_tv=tv(x.count, ref.count),
        tile_tv=float(
            np.mean([tv(x.tile_counts[t], ref.tile_counts[t]) for t in x.tile_counts])
        ),
        seam_tv=tv(x.seam_count, ref.seam_count),
        flux_w1=w1(x.total_flux, ref.total_flux),
        map_l1_seam=(x.map - ref.map)[smask].abs().sum().item(),
        map_l1_inner=(x.map - ref.map)[~smask].abs().sum().item(),
        mag_l1=(x.mag_hist - ref.mag_hist).abs().sum().item(),
    )


def total_cost(run):
    out = dict(mh_proposals=0, patch_pixel_evals=0, dense_pixel_evals=0)
    for d in run.get("diagnostics", []):
        for k in out:
            out[k] += d.get("cost", {}).get(k, 0)
    return out


def per_run_scores(cfg, method, regions, seeds, gen):
    rd, td = cfg.layout.region_dim, cfg.layout.tile_dim
    smask = seam_mask(rd, td)
    rows = []
    for i in regions:
        image = f"real{i}"
        R = {s: load(cfg, "R", image, s) for s in cfg.seeds}
        if any(v is None for v in R.values()):
            continue
        for s in seeds:
            run = load(cfg, method, image, s)
            if run is None:
                continue
            ref = Post(pool([R[t] for t in cfg.seeds if t != s]), rd, td)
            x = Post(thin(run, N_SCORE, gen), rd, td)
            d = distances(x, ref, smask)
            color_l1 = {}
            for c in range(4):
                tiles = [t for t in x.tile_counts if checkerboard_color(*t) == c]
                v = 0.0
                for a, b in tiles:
                    sl = (slice(a * td, (a + 1) * td), slice(b * td, (b + 1) * td))
                    v += (x.map - ref.map)[sl].abs().sum().item()
                color_l1[c] = v / max(len(tiles), 1)
            full = Post(run, rd, td)
            rows.append(
                dict(
                    region=i,
                    seed=s,
                    seconds=run["seconds"],
                    cost=total_cost(run),
                    color_l1=color_l1,
                    distinct=float(np.median(list(full.distinct.values()))),
                    distinct_min=min(full.distinct.values()),
                    num_particles=run["num_particles"],
                    **d,
                )
            )
    return rows


def summarize(rows):
    regions = sorted({r["region"] for r in rows})
    out = {}
    for k in DIST + ["seconds"]:
        out[k] = float(
            np.median(
                [np.mean([r[k] for r in rows if r["region"] == g]) for g in regions]
            )
        )
    for c in range(4):
        out[f"color{c}"] = float(
            np.median(
                [
                    np.mean([r["color_l1"][c] for r in rows if r["region"] == g])
                    for g in regions
                ]
            )
        )
    out["distinct"] = float(np.median([r["distinct"] for r in rows]))
    out["distinct_min"] = int(min(r["distinct_min"] for r in rows))
    for k in ("mh_proposals", "patch_pixel_evals"):
        out[k] = float(np.median([r["cost"][k] for r in rows]))
    out["runs"] = len(rows)
    return out


def bias_test(cfg, method, regions, seeds, gen):
    """Distance of pooled method seeds to pooled R; vs pooled R20 to pooled R."""
    rd, td = cfg.layout.region_dim, cfg.layout.tile_dim
    smask = seam_mask(rd, td)
    vals = []
    for i in regions:
        image = f"real{i}"
        R = [load(cfg, "R", image, s) for s in cfg.seeds]
        runs = [load(cfg, method, image, s) for s in seeds]
        if any(v is None for v in R + runs):
            continue
        n = sum(min(r["num_particles"], N_SCORE) for r in runs)
        x = Post(thin(pool([thin(r, N_SCORE, gen) for r in runs]), n, gen), rd, td)
        vals.append(distances(x, Post(pool(R), rd, td), smask))
    if not vals:
        return None
    return {k: float(np.median([v[k] for v in vals])) for k in DIST}


def sbc(cfg, params, method):
    syn = torch.load(os.path.join(cfg.paths.data, "synthetic.pt"))
    rd = cfg.layout.region_dim
    thr = params["flux_detection_threshold"]
    inside = ((syn["true_locs"] > 0) & (syn["true_locs"] < rd)).all(-1)
    det = inside & (syn["true_fluxes"] > thr)
    tc, tf = det.sum(-1), (syn["true_fluxes"] * det).sum(-1)
    gen = torch.Generator().manual_seed(0)
    ranks = {"count": [], "flux": []}
    cover = {(k, lvl): [] for k in ranks for lvl in (0.5, 0.9)}
    for i in range(cfg.synthetic.num_images):
        run = load(cfg, method, f"synth{i}", 0)
        if run is None:
            continue
        x = Post(run, rd, cfg.layout.tile_dim)
        for k, draws, truth in (
            ("count", x.count.float(), tc[i].float()),
            ("flux", x.total_flux, tf[i].float()),
        ):
            u = torch.rand(1, generator=gen).item()
            ranks[k].append(
                (
                    ((draws < truth).sum() + u * (draws == truth).sum()) / len(draws)
                ).item()
            )
            for lvl in (0.5, 0.9):
                q = torch.quantile(draws, torch.tensor([(1 - lvl) / 2, (1 + lvl) / 2]))
                cover[(k, lvl)].append(float(q[0] <= truth <= q[1]))
    if not ranks["count"]:
        return None
    out = dict(images=len(ranks["count"]))
    for k in ranks:
        r = np.array(ranks[k])
        h = np.histogram(r, bins=5, range=(0, 1))[0]
        e = len(r) / 5
        out[f"{k}_hist"] = "/".join(map(str, h))
        out[f"{k}_chi2"] = float(((h - e) ** 2 / e).sum())
        out[f"{k}_cov50"] = float(np.mean(cover[(k, 0.5)]))
        out[f"{k}_cov90"] = float(np.mean(cover[(k, 0.9)]))
    return out


def fmt(rows, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                f"{r[c]:.3g}" if isinstance(r[c], float) else str(r[c]) for c in cols
            )
            + " |"
        )
    return "\n".join(lines)


def main():
    cfg = load_config()
    params = load_params(cfg)
    gen = torch.Generator().manual_seed(0)
    regions = list(range(cfg.regions.num_real))
    gate = "--gate" in sys.argv
    methods = [("R", list(cfg.seeds)), ("R20", list(cfg.seeds[:2]))]
    if not gate:
        methods += [(m, list(cfg.seeds[:3])) for m in ("D", "Cw2", "Cw2t16")]
    out = ["# 32x32 scaling study", ""]
    rows = []
    r_sum = None
    for m, seeds in methods:
        pr = per_run_scores(cfg, m, regions, seeds, gen)
        if not pr:
            continue
        s = summarize(pr)
        if m == "R":
            r_sum = s
        s["method"] = m
        s["max_ratio"] = (
            max(s[k] / max(r_sum[k], 1e-12) for k in DIST) if r_sum else float("nan")
        )
        rows.append(s)
    out += ["## Accuracy vs R (median over regions of the seed mean)", ""]
    out.append(fmt(rows, ["method", "runs"] + DIST + ["max_ratio"]))
    out += ["", "## Per-tile map L1 by checkerboard color; diversity; cost", ""]
    out.append(
        fmt(
            rows,
            [
                "method",
                "color0",
                "color1",
                "color2",
                "color3",
                "distinct",
                "distinct_min",
                "mh_proposals",
                "patch_pixel_evals",
                "seconds",
            ],
        )
    )
    out += ["", "## Bias test: pooled seeds vs pooled R (R20 row = yardstick)", ""]
    brow = []
    for m, seeds in methods[1:]:
        b = bias_test(cfg, m, regions, seeds, gen)
        if b:
            brow.append(dict(method=m, **b))
    if brow:
        out.append(fmt(brow, ["method"] + DIST))
    out += ["", "## Synthetic images: SBC (5 bins; chi^2 5% critical value 9.49)", ""]
    srow = []
    for m in ["R"] + ([] if gate else ["D", "Cw2", "Cw2t16"]):
        s = sbc(cfg, params, m)
        if s:
            srow.append(dict(method=m, **s))
    if srow:
        out.append(
            fmt(
                srow,
                [
                    "method",
                    "images",
                    "count_hist",
                    "count_chi2",
                    "count_cov50",
                    "count_cov90",
                    "flux_hist",
                    "flux_chi2",
                    "flux_cov50",
                    "flux_cov90",
                ],
            )
        )
    text = "\n".join(out) + "\n"
    name = "gate.md" if gate else "summary.md"
    with open(os.path.join(cfg.paths.results, name), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
