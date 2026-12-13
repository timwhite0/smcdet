#!/usr/bin/env python
"""Analyze the head-to-head experiment.

Real images: every run (method m, region i, seed s) is compared with the pooled
reference R over seeds != s of the same region, so R's own score is the noise
floor measured the same way as everyone else's. Distances:

    count_tv       total-variation distance of the detected-count posterior
    quadrant_tv    mean TV over the four 8x8 quadrants' counts
    seam_tv        TV of the count of detections within 2 px of a seam
    flux_w1        Wasserstein-1 distance of total detected flux (nmgy)
    map_l1_seam    L1 distance of the per-pixel expected-detection map, seam pixels
    map_l1_inner   same, non-seam pixels
    mag_l1         L1 distance of expected counts in magnitude bins
    duplicates     expected number of detection pairs < 0.5 px apart across a seam

Synthetic images: simulation-based calibration of the detected count and total
detected flux (normalized ranks of the truth among posterior draws) and coverage
of central 50% and 90% intervals.

Writes results/summary.md and prints it.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from common import load_config, load_params  # noqa: E402

METHODS = ["R", "R20", "D", "D0", "Cw0", "Cw2", "Cw4", "Cw2r6"]
# misspecified window/padding scheme, kept for reference (results/legacy/)
LEGACY = ["legacy/C4", "legacy/C8"]
SBC_METHODS = ["R", "D", "Cw0", "Cw2", "Cw4"] + LEGACY
MAG_BINS = torch.tensor([16.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0])


def load(cfg, method, image, seed):
    f = os.path.join(cfg.paths.results, method, f"{image}_seed{seed}.pt")
    return torch.load(f) if os.path.exists(f) else None


class Posterior:
    """Summaries of one run's detected sources."""

    def __init__(self, runs, region_dim, seam):
        self.N = sum(r["num_particles"] for r in runs)
        parts, locs, fluxes, off = [], [], [], 0
        for r in runs:
            parts.append(r["particle"].long() + off)
            locs.append(r["locs"])
            fluxes.append(r["fluxes"])
            off += r["num_particles"]
        self.particle = torch.cat(parts)
        self.locs = torch.cat(locs)
        self.fluxes = torch.cat(fluxes)
        self.rd, self.seam = region_dim, seam
        self.count = torch.bincount(self.particle, minlength=self.N)
        self.total_flux = torch.zeros(self.N).index_add_(0, self.particle, self.fluxes)

        h, w = self.locs[:, 0], self.locs[:, 1]
        self.quadrant_counts = []
        for qh in (h < seam, h >= seam):
            for qw in (w < seam, w >= seam):
                m = qh & qw
                self.quadrant_counts.append(
                    torch.bincount(self.particle[m], minlength=self.N)
                )
        near = ((h - seam).abs() < 2) | ((w - seam).abs() < 2)
        self.seam_count = torch.bincount(self.particle[near], minlength=self.N)

        ph = h.floor().long().clamp(0, region_dim - 1)
        pw = w.floor().long().clamp(0, region_dim - 1)
        self.map = torch.zeros(region_dim, region_dim)
        self.map.index_put_((ph, pw), torch.ones_like(h), accumulate=True)
        self.map /= self.N

        mags = 22.5 - 2.5 * torch.log10(self.fluxes)
        self.mag_hist = (
            torch.bincount(torch.bucketize(mags, MAG_BINS), minlength=len(MAG_BINS) + 1)
            / self.N
        )
        self.duplicates = self._duplicates()

    def _duplicates(self):
        order = torch.argsort(self.particle, stable=True)
        p, loc = self.particle[order], self.locs[order]
        if len(p) == 0:
            return 0.0
        kmax = int(self.count.max())
        start = torch.cumsum(self.count, 0) - self.count
        slot = torch.arange(len(p)) - start[p]
        L = torch.full((self.N, kmax, 2), float("nan"))
        L[p, slot] = loc
        dist = (L[:, :, None] - L[:, None, :]).norm(dim=-1)
        side_h = L[..., 0] >= self.seam
        side_w = L[..., 1] >= self.seam
        across = (side_h[:, :, None] != side_h[:, None, :]) | (
            side_w[:, :, None] != side_w[:, None, :]
        )
        close = (dist < 0.5) & across
        close = torch.triu(close, diagonal=1)
        return close.sum().item() / self.N


def tv(a, b):
    n = int(max(a.max(), b.max())) + 1
    pa = torch.bincount(a, minlength=n).float() / len(a)
    pb = torch.bincount(b, minlength=n).float() / len(b)
    return 0.5 * (pa - pb).abs().sum().item()


def w1(a, b, num=2000):
    q = (torch.arange(num) + 0.5) / num
    return (
        (torch.quantile(a.float(), q) - torch.quantile(b.float(), q))
        .abs()
        .mean()
        .item()
    )


def seam_mask(rd, seam):
    idx = torch.arange(rd) + 0.5
    near = (idx - seam).abs() < 2
    return near[:, None] | near[None, :]


def distances(x, ref, smask):
    return dict(
        count_tv=tv(x.count, ref.count),
        quadrant_tv=float(
            np.mean([tv(a, b) for a, b in zip(x.quadrant_counts, ref.quadrant_counts)])
        ),
        seam_tv=tv(x.seam_count, ref.seam_count),
        flux_w1=w1(x.total_flux, ref.total_flux),
        map_l1_seam=(x.map - ref.map)[smask].abs().sum().item(),
        map_l1_inner=(x.map - ref.map)[~smask].abs().sum().item(),
        mag_l1=(x.mag_hist - ref.mag_hist).abs().sum().item(),
    )


def fmt_table(rows, cols, title):
    out = [f"\n### {title}\n", "| " + " | ".join(cols) + " |"]
    out.append("|" + "---|" * len(cols))
    for r in rows:
        out.append(
            "| "
            + " | ".join(
                (f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c])) for c in cols
            )
            + " |"
        )
    return "\n".join(out)


def analyze_real(cfg, rd, seam):
    seeds = list(cfg.seeds)
    smask = seam_mask(rd, seam)
    per_run = []  # dicts: method, region, seed, distances, summaries
    for i in range(cfg.regions.num_real):
        image = f"real{i}"
        ref_runs = {s: load(cfg, "R", image, s) for s in seeds}
        if any(v is None for v in ref_runs.values()):
            continue
        for m in METHODS + LEGACY:
            for s in seeds:
                run = load(cfg, m, image, s)
                if run is None:
                    continue
                pool = [ref_runs[t] for t in seeds if t != s]
                ref = Posterior(pool, rd, seam)
                x = Posterior([run], rd, seam)
                per_run.append(
                    dict(
                        method=m,
                        region=i,
                        seed=s,
                        seconds=run["seconds"],
                        mean_count=x.count.float().mean().item(),
                        mean_flux=x.total_flux.mean().item(),
                        duplicates=x.duplicates,
                        **distances(x, ref, smask),
                    )
                )
    return per_run


def summarize_real(per_run):
    keys = [
        "count_tv",
        "quadrant_tv",
        "seam_tv",
        "flux_w1",
        "map_l1_seam",
        "map_l1_inner",
        "mag_l1",
        "duplicates",
        "seconds",
    ]
    rows = []
    for m in METHODS + LEGACY:
        runs = [r for r in per_run if r["method"] == m]
        if not runs:
            continue
        row = dict(method=m, runs=len(runs))
        for k in keys:
            # mean over seeds within region, then median over regions
            regions = sorted({r["region"] for r in runs})
            per_region = [
                np.mean([r[k] for r in runs if r["region"] == g]) for g in regions
            ]
            row[k] = float(np.median(per_region))
        # between-seed spread of the posterior mean count / flux (mean over regions)
        for k in ("mean_count", "mean_flux"):
            sds = []
            for g in sorted({r["region"] for r in runs}):
                v = [r[k] for r in runs if r["region"] == g]
                if len(v) > 1:
                    sds.append(np.std(v, ddof=1))
            row[f"sd_{k}"] = float(np.mean(sds)) if sds else float("nan")
        rows.append(row)
    # decision rule: within 2x of R's own distance on every distance metric
    r_row = next((r for r in rows if r["method"] == "R"), None)
    if r_row:
        dist_keys = keys[:7]
        for row in rows:
            row["max_ratio_to_R"] = max(
                row[k] / max(r_row[k], 1e-12) for k in dist_keys
            )
    return rows


def sbc(cfg, params, rd):
    syn = torch.load(os.path.join(cfg.paths.data, "synthetic.pt"))
    thr = params["flux_detection_threshold"]
    inside = ((syn["true_locs"] > 0) & (syn["true_locs"] < rd)).all(-1)
    det = inside & (syn["true_fluxes"] > thr)
    true_count = det.sum(-1)
    true_flux = (syn["true_fluxes"] * det).sum(-1)
    gen = torch.Generator().manual_seed(0)
    rows = []
    for m in SBC_METHODS:
        ranks = {"count": [], "flux": []}
        cover = {(k, lvl): [] for k in ("count", "flux") for lvl in (0.5, 0.9)}
        for i in range(cfg.synthetic.num_images):
            run = load(cfg, m, f"synth{i}", cfg.seeds[0])
            if run is None:
                continue
            x = Posterior([run], rd, rd / 2)
            for k, draws, truth in (
                ("count", x.count.float(), true_count[i].float()),
                ("flux", x.total_flux, true_flux[i]),
            ):
                below = (draws < truth).float().sum()
                ties = (draws == truth).float().sum()
                u = torch.rand(1, generator=gen).item()
                ranks[k].append(((below + u * ties) / len(draws)).item())
                for lvl in (0.5, 0.9):
                    lo, hi = torch.quantile(
                        draws, torch.tensor([(1 - lvl) / 2, (1 + lvl) / 2])
                    )
                    cover[(k, lvl)].append(float(lo <= truth <= hi))
        if not ranks["count"]:
            continue
        row = dict(method=m, images=len(ranks["count"]))
        for k in ("count", "flux"):
            r = np.array(ranks[k])
            hist = np.histogram(r, bins=5, range=(0, 1))[0]
            expected = len(r) / 5
            row[f"{k}_chi2"] = float(((hist - expected) ** 2 / expected).sum())
            row[f"{k}_rank_hist"] = "/".join(str(v) for v in hist)
            row[f"{k}_cov50"] = float(np.mean(cover[(k, 0.5)]))
            row[f"{k}_cov90"] = float(np.mean(cover[(k, 0.9)]))
        rows.append(row)
    return rows


def main():
    cfg = load_config(sys.argv[1:])  # optional key=value overrides
    params = load_params(cfg)
    rd = cfg.layout.region_dim
    seam = rd / 2
    per_run = analyze_real(cfg, rd, seam)
    rows = summarize_real(per_run)
    out = [
        "# Head-to-head summary",
        "",
        "Real M71 regions: distances to the pooled reference (R, other seeds).",
        "Each entry: mean over seeds within a region, then median over regions.",
        "`max_ratio_to_R` is the largest ratio, over the seven distance metrics, of",
        "the method's distance to R's own (seed-held-out) distance.",
    ]
    out.append(
        fmt_table(
            rows,
            ["method", "runs", "count_tv", "quadrant_tv", "seam_tv", "flux_w1"]
            + ["map_l1_seam", "map_l1_inner", "mag_l1", "max_ratio_to_R"],
            "Accuracy relative to the reference",
        )
    )
    out.append(
        fmt_table(
            rows,
            ["method", "duplicates", "sd_mean_count", "sd_mean_flux", "seconds"],
            "Seam duplicates, between-seed spread, and runtime (s)",
        )
    )
    srows = sbc(cfg, params, rd)
    if srows:
        out.append(
            fmt_table(
                srows,
                ["method", "images", "count_rank_hist", "count_chi2"]
                + ["count_cov50", "count_cov90", "flux_rank_hist", "flux_chi2"]
                + ["flux_cov50", "flux_cov90"],
                "Synthetic images: SBC rank histograms (5 bins), chi^2 (4 df; "
                "5% critical value 9.49), interval coverage",
            )
        )
    text = "\n".join(out) + "\n"
    with open(os.path.join(cfg.paths.results, "summary.md"), "w") as f:
        f.write(text)
    torch.save(per_run, os.path.join(cfg.paths.results, "per_run.pt"))
    print(text)


if __name__ == "__main__":
    main()
