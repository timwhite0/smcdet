#!/usr/bin/env python
"""Figures for the head-to-head experiment (results/figures/).

Synthetic images (truth known):
    synth_confmat         true vs. posterior detected count, per method
    synth_flux_coverage   nominal vs. empirical coverage of total-flux intervals
    synth_flux_intervals  90% intervals of total flux vs. truth (R, best Cw)
    synth_matching        precision / recall / F1 by magnitude
    synth_clf             total and matched counts by magnitude
    synth_sbc             SBC rank histograms (count, total flux)
Real M71 regions (truth: Hubble):
    real_maps             image + Hubble stars, per-pixel expected detections
    real_matching         precision / recall / F1 by magnitude
    real_clf              total and matched counts by magnitude
Comparison with the reference (real regions):
    ratio_to_R            per-region distance / R's own distance, per metric
    cost_accuracy         runtime vs. max ratio to R
    seam_counts           seam-band count posterior in the most crowded region

Conventions follow experiments/deprecated/m71_checkerboard_v1/results/results.ipynb (the manuscript's
figures): precision/recall/F1 are computed per posterior catalog, pooled over
images; the band is a 90% bootstrap interval (over the 200 catalogs) of their
mean, Bonferroni-corrected over 3 metrics x bins. Each SMC posterior is seed 0
of its (method, image) unless stated otherwise.

Usage: plots.py   (run analyze.py and metrics.py first)
"""

import os
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import metrics as M  # noqa: E402
from analyze import Posterior  # noqa: E402
from common import load_config, load_params  # noqa: E402

from smcdet.metrics import compute_precision_recall_f1  # noqa: E402

# Colors: three families validated all-pairs (dataviz validator, light mode);
# the checkerboard variants are an ordinal one-hue ramp (light -> dark = w).
STYLE = {
    "R": dict(color="#257de0", marker="o", ls="-", label="Reference (R)"),
    "D": dict(color="#f47230", marker="s", ls="-", label="DC-SMC (D)"),
    "Cw0": dict(color="#3cbf9c", marker="^", ls="-", label="Checkerboard, w=0"),
    "Cw2": dict(color="#00876c", marker="v", ls="-", label="Checkerboard, w=2"),
    "Cw4": dict(color="#00503f", marker="D", ls="-", label="Checkerboard, w=4"),
    "Cw2r6": dict(color="#00876c", marker="P", ls=":", label="Checkerboard, w=2, r=6"),
    "SEP": dict(color="#6b6b6b", marker="x", ls="--", label="Source Extractor"),
    "D0": dict(color="#9c9c9c", marker="s", ls=":", label="DC-SMC, naive merges"),
    "R20": dict(color="#257de0", marker="h", ls=":", label="Reference, 2N"),
    "legacy/C4": dict(color="#9c9c9c", marker="<", ls=":", label="Old checkerboard C4"),
    "legacy/C8": dict(color="#9c9c9c", marker=">", ls=":", label="Old checkerboard C8"),
}
TRUTH = dict(color="black", marker="*", ls="-", label="True catalog")
MAIN = ["R", "D", "Cw0", "Cw2", "Cw4"]
TEXT = "#333333"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "axes.edgecolor": "#888888",
        "axes.labelcolor": TEXT,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "lines.markersize": 5,
        "savefig.dpi": 250,
    }
)


def save(fig, cfg, name):
    d = os.path.join(cfg.paths.results, "figures")
    os.makedirs(d, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def load(cfg, method, image, seed=0):
    f = os.path.join(cfg.paths.results, method, f"{image}_seed{seed}.pt")
    return torch.load(f) if os.path.exists(f) else None


def available(cfg, methods, kind, seed=0):
    n = cfg.regions.num_real if kind == "real" else cfg.synthetic.num_images
    out = []
    for m in methods:
        if all(
            os.path.exists(
                os.path.join(cfg.paths.results, m, f"{kind}{i}_seed{seed}.pt")
            )
            for i in range(n)
        ):
            out.append(m)
    return out


def posteriors(cfg, method, kind, rd):
    n = cfg.regions.num_real if kind == "real" else cfg.synthetic.num_images
    return [Posterior([load(cfg, method, f"{kind}{i}")], rd, rd / 2) for i in range(n)]


def truth_summaries(cfg, params, kind):
    tr = M.truths(cfg, params, kind)
    return (
        torch.tensor([len(f) for _, f in tr]),
        torch.tensor([float(f.sum()) for _, f in tr]),
    )


def bin_labels(bins):
    b = bins.tolist()
    return [f"<{b[0]:g}"] + [f"[{b[t]:g}, {b[t + 1]:g})" for t in range(len(b) - 1)]


# ----------------------------------------------------------------------------
# synthetic: counts and total flux
# ----------------------------------------------------------------------------


def fig_confmat(cfg, params, methods, rd):
    true_count, _ = truth_summaries(cfg, params, "synth")
    kmax = int(true_count.max()) + 4
    fig, axes = plt.subplots(
        1,
        len(methods),
        figsize=(2.6 * len(methods), 3.0),
        sharey=True,
        layout="constrained",
    )
    fracs = {}
    for m in methods:
        mat = np.zeros((kmax + 1, kmax + 1))
        for i, p in enumerate(posteriors(cfg, m, "synth", rd)):
            c = p.count.clamp(max=kmax)
            mat[int(true_count[i])] += np.bincount(c.numpy(), minlength=kmax + 1) / len(
                c
            )
        rows = mat.sum(1, keepdims=True)
        fracs[m] = np.divide(mat, rows, out=np.zeros_like(mat), where=rows > 0)
    # scale to the posterior panels; Source Extractor's 0/1 rows saturate
    vmax = max(f.max() for m, f in fracs.items() if m != "SEP")
    for ax, m in zip(np.atleast_1d(axes), methods):
        im = ax.imshow(fracs[m], origin="lower", cmap="Blues", vmin=0, vmax=vmax)
        ax.plot([0, kmax], [0, kmax], color="#888888", lw=0.8, ls=":")
        ax.set_title(STYLE[m]["label"], fontsize=9)
        ax.set_xlim(-0.5, kmax + 0.5)
        ax.set_ylim(true_count.min() - 0.5, true_count.max() + 0.5)
    np.atleast_1d(axes)[0].set_ylabel("True detected count")
    fig.supxlabel(
        "Detected count (posterior draws; Source Extractor: its estimate)", fontsize=10
    )
    fig.colorbar(im, ax=axes, shrink=0.8, label="Share of mass, per true count")
    save(fig, cfg, "synth_confmat")


def fig_flux_coverage(cfg, params, methods, rd):
    _, true_flux = truth_summaries(cfg, params, "synth")
    levels = np.arange(0.05, 1.0, 0.05)
    n = len(true_flux)
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    # binomial 90% band for n images under correct calibration
    from scipy.stats import binom

    lo = binom.ppf(0.05, n, levels) / n
    hi = binom.ppf(0.95, n, levels) / n
    ax.fill_between(
        levels, lo, hi, color="#dddddd", lw=0, label=f"90% band, {n} images"
    )
    ax.plot([0, 1], [0, 1], color="#888888", lw=0.8, ls=":")
    for m in methods:
        ps = posteriors(cfg, m, "synth", rd)
        emp = []
        for lvl in levels:
            cov = []
            for p, t in zip(ps, true_flux):
                q = torch.quantile(
                    p.total_flux.float(),
                    torch.tensor([0.5 - lvl / 2, 0.5 + lvl / 2]).float(),
                )
                cov.append(float(q[0] <= t <= q[1]))
            emp.append(np.mean(cov))
        s = STYLE[m]
        ax.plot(
            levels,
            emp,
            color=s["color"],
            marker=s["marker"],
            ls=s["ls"],
            label=s["label"],
        )
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("Total detected flux, synthetic images")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, cfg, "synth_flux_coverage")


def fig_flux_intervals(cfg, params, methods, rd):
    _, true_flux = truth_summaries(cfg, params, "synth")
    fig, axes = plt.subplots(
        1, len(methods), figsize=(3.6 * len(methods), 3.6), sharey=True
    )
    for ax, m in zip(np.atleast_1d(axes), methods):
        ps = posteriors(cfg, m, "synth", rd)
        q = torch.stack(
            [
                torch.quantile(p.total_flux.float(), torch.tensor([0.05, 0.95]))
                for p in ps
            ]
        )
        cov = (q[:, 0] <= true_flux) & (true_flux <= q[:, 1])
        for i in range(len(ps)):
            c = STYLE[m]["color"] if cov[i] else "#c98a00"
            ax.vlines(true_flux[i], q[i, 0].clamp(min=1e-2), q[i, 1], color=c, lw=1.3)
        ax.plot([1e-1, 1e4], [1e-1, 1e4], color="#888888", ls=":", lw=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        lim = (0.5 * true_flux.min().item(), 3 * true_flux.max().item())
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_title(
            f"{STYLE[m]['label']}: {100 * cov.float().mean():.0f}% cover", fontsize=9
        )
        ax.set_xlabel("True total detected flux (nmgy)")
    np.atleast_1d(axes)[0].set_ylabel("90% interval (nmgy)")
    save(fig, cfg, "synth_flux_intervals")


def fig_sbc(cfg, params, methods, rd):
    true_count, true_flux = truth_summaries(cfg, params, "synth")
    gen = torch.Generator().manual_seed(0)
    nb = 5
    fig, axes = plt.subplots(
        2, len(methods), figsize=(2.4 * len(methods), 4.4), sharey=True, sharex=True
    )
    n = len(true_count)
    from scipy.stats import binom

    lo, hi = binom.ppf(0.05, n, 1 / nb), binom.ppf(0.95, n, 1 / nb)
    for j, m in enumerate(methods):
        ps = posteriors(cfg, m, "synth", rd)
        for r, (name, getter, truth) in enumerate(
            (
                ("Detected count", lambda p: p.count.float(), true_count.float()),
                ("Total detected flux", lambda p: p.total_flux, true_flux),
            )
        ):
            ranks = []
            for p, t in zip(ps, truth):
                d = getter(p)
                u = torch.rand(1, generator=gen).item()
                ranks.append(
                    ((d < t).float().sum() + u * (d == t).float().sum()).item() / len(d)
                )
            ax = axes[r, j]
            ax.axhspan(lo, hi, color="#dddddd", lw=0)
            ax.hist(ranks, bins=nb, range=(0, 1), color=STYLE[m]["color"], rwidth=0.92)
            if r == 0:
                ax.set_title(STYLE[m]["label"], fontsize=9)
            if j == 0:
                ax.set_ylabel(f"{name}\nimages")
            if r == 1:
                ax.set_xlabel("Normalized rank of truth")
    fig.suptitle(
        "Simulation-based calibration (gray: 90% range per bin if calibrated)", y=1.02
    )
    save(fig, cfg, "synth_sbc")


# ----------------------------------------------------------------------------
# matching (synthetic and real)
# ----------------------------------------------------------------------------


def prf_bands(res, num_boot=10000, alpha=0.1):
    p, r, f = compute_precision_recall_f1(
        res["true_total"], res["true_matches"], res["est_total"], res["est_matches"]
    )  # each [num_catalogs, bins]
    nbins = p.shape[1]
    out = {}
    g = torch.Generator().manual_seed(0)
    for name, v in (("precision", p), ("recall", r), ("f1", f)):
        if v.shape[0] == 1:
            out[name] = (v[0], v[0], v[0])
            continue
        idx = torch.randint(0, v.shape[0], (num_boot, v.shape[0]), generator=g)
        boot = v[idx].mean(1)  # [num_boot, bins]
        a = alpha / (3 * nbins)
        out[name] = (
            boot.mean(0),
            torch.quantile(boot, a, dim=0),
            torch.quantile(boot, 1 - a, dim=0),
        )
    return out


def fig_matching(cfg, params, kind, methods):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    bins = None
    for m in methods:
        res = M.get(cfg, params, kind, m)
        if res is None:
            continue
        bins = res["bins"]
        x = np.arange(len(bins))
        bands = prf_bands(res)
        s = STYLE[m]
        for ax, name in zip(axes, ("precision", "recall", "f1")):
            mean, lo, hi = bands[name]
            ax.plot(
                x,
                mean,
                color=s["color"],
                marker=s["marker"],
                ls=s["ls"],
                label=s["label"],
            )
            if m != "SEP":
                ax.fill_between(x, lo, hi, color=s["color"], alpha=0.18, lw=0)
    tt = M.get(cfg, params, kind, methods[0])["true_total"][:, 0].sum(0)
    for ax, name in zip(axes, ("Precision", "Recall", "F1 score")):
        ax.set_ylabel(name)
        ax.set_ylim(0, 1.05)
        ax.set_xticks(np.arange(len(bins)))
        ax.set_xticklabels(
            [f"{lab}\nn={int(n)}" for lab, n in zip(bin_labels(bins), tt)],
            rotation=45,
            ha="right",
            rotation_mode="anchor",
            fontsize=8,
        )
        ax.set_xlabel("r-band magnitude (fainter →)")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        bbox_to_anchor=(0.5, 0.95),
    )
    truth = "Hubble catalog" if kind == "real" else "true catalog"
    fig.suptitle(
        f"{'M71 regions' if kind == 'real' else 'Synthetic images'}: detections matched "
        f"to the {truth} (n = true stars per bin)",
        y=1.0,
    )
    save(fig, cfg, f"{kind}_matching")


def fig_clf(cfg, params, kind, methods):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    res0 = M.get(cfg, params, kind, methods[0])
    bins = res0["bins"]
    x = np.arange(len(bins))
    axes[0].plot(x, res0["true_total"][:, 0].sum(0), **{**TRUTH, "ms": 9})
    offsets = np.linspace(-0.2, 0.2, len(methods))
    for off, m in zip(offsets, methods):
        res = M.get(cfg, params, kind, m)
        if res is None:
            continue
        s = STYLE[m]
        for ax, key in zip(axes, ("est_total", "est_matches")):
            v = res[key].sum(0)  # [catalogs, bins]
            med = v.median(0).values
            ax.plot(
                x + off,
                med,
                color=s["color"],
                marker=s["marker"],
                ls=s["ls"],
                label=s["label"],
            )
            if v.shape[0] > 1:
                ax.vlines(
                    x + off,
                    torch.quantile(v, 0.05, dim=0),
                    torch.quantile(v, 0.95, dim=0),
                    color=s["color"],
                    lw=1.2,
                )
    axes[0].set_ylabel("Number of stars")
    axes[0].set_title("Total")
    axes[1].set_title("Matched to a true star")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(
            bin_labels(bins),
            rotation=45,
            ha="right",
            rotation_mode="anchor",
            fontsize=8,
        )
        ax.set_xlabel("r-band magnitude (fainter →)")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        bbox_to_anchor=(0.5, 0.99),
    )
    save(fig, cfg, f"{kind}_clf")


# ----------------------------------------------------------------------------
# real: detection maps
# ----------------------------------------------------------------------------


def fig_maps(cfg, params, methods, rd, regions=(0, 5, 8)):
    real = torch.load(os.path.join(cfg.paths.data, "real.pt"))
    tr = M.truths(cfg, params, "real")
    bg = params["background"]
    seam = rd / 2
    ncol = len(methods) + 1
    fig, axes = plt.subplots(
        len(regions),
        ncol,
        figsize=(1.9 * ncol + 1.0, 1.95 * len(regions)),
        squeeze=False,
        layout="constrained",
    )
    vmax = 0.0
    maps = {}
    for i in regions:
        for m in methods:
            maps[i, m] = Posterior([load(cfg, m, f"real{i}")], rd, seam).map
            vmax = max(vmax, maps[i, m].max().item())
    ext = (0, rd, rd, 0)
    for r, i in enumerate(regions):
        ax = axes[r, 0]
        ax.imshow(
            np.arcsinh((real["images"][i] - bg).clamp(min=0) / 20),
            cmap="gray_r",
            extent=ext,
        )
        lc, f = tr[i]
        ax.scatter(
            lc[:, 1],
            lc[:, 0],
            s=12 + 6 * np.log10(f.numpy() / 0.25),
            facecolors="none",
            edgecolors="#c98a00",
            lw=1,
        )
        ax.set_ylabel(f"region {i}\n({len(f)} Hubble stars)")
        for c, m in enumerate(methods, start=1):
            ax = axes[r, c]
            im = ax.imshow(maps[i, m], cmap="Blues", vmin=0, vmax=vmax, extent=ext)
            ax.scatter(lc[:, 1], lc[:, 0], s=10, marker="+", color="#c98a00", lw=0.8)
            if r == 0:
                ax.set_title(STYLE[m]["label"], fontsize=8)
        for ax in axes[r]:
            ax.axhline(seam, color="#888888", lw=0.6, ls="--")
            ax.axvline(seam, color="#888888", lw=0.6, ls="--")
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_title("Image + Hubble stars", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.6, label="Expected detections per pixel")
    save(fig, cfg, "real_maps")


def fig_detections(cfg, params, kind, i, methods, num_catalogs=1000):
    """Detected locations over the image, in the style of the manuscript's
    m71_detections_count*_all figures (experiments/deprecated/m71/results):
    gray image, stars colored by flux ('Wistia', linear), true catalog at left,
    an ensemble of posterior catalogs per sampler, Source Extractor at right.

    Our runs store detected stars inside the image only, so (unlike the old
    figure) no padding sources appear. num_catalogs random posterior catalogs
    are drawn per panel to keep the 16x16 panels legible.
    """
    if kind == "real":
        image = torch.load(os.path.join(cfg.paths.data, "real.pt"))["images"][i]
    else:
        image = torch.load(os.path.join(cfg.paths.data, "synthetic.pt"))["images"][i]
    tl, tf = M.truths(cfg, params, kind)[i]
    rd, seam = cfg.layout.region_dim, cfg.layout.region_dim / 2
    g = torch.Generator().manual_seed(i)

    runs = {m: load(cfg, m, f"{kind}{i}") for m in methods}
    samples = {}
    for m, run in runs.items():
        if m == "SEP":
            samples[m] = (run["locs"], run["fluxes"])
            continue
        keep = torch.randperm(run["num_particles"], generator=g)[:num_catalogs]
        mask = torch.isin(run["particle"].long(), keep)
        samples[m] = (run["locs"][mask], run["fluxes"][mask])
    post = torch.cat([f for m, (_, f) in samples.items() if m != "SEP"])
    vmin = min(tf.min().item(), torch.quantile(post, 0.05).item()) if len(tf) else 0.25
    vmax = min(tf.max().item(), torch.quantile(post, 0.95).item()) if len(tf) else 10.0

    titles = {"truth": "Hubble catalog" if kind == "real" else "True catalog"}
    panels = ["truth"] + list(methods)
    fig, axes = plt.subplots(
        1, len(panels), figsize=(2.55 * len(panels) + 0.8, 2.9), layout="constrained"
    )
    for ax, p in zip(axes, panels):
        ax.imshow(image, cmap="gray", extent=(0, rd, rd, 0))
        if p == "truth":
            sc = ax.scatter(
                tl[:, 1],
                tl[:, 0],
                c=tf,
                cmap="Wistia",
                vmin=vmin,
                vmax=vmax,
                marker="*",
                s=170,
                edgecolors="black",
                linewidths=0.6,
            )
        else:
            lc, f = samples[p]
            single = p == "SEP"
            ax.scatter(
                lc[:, 1],
                lc[:, 0],
                c=f,
                cmap="Wistia",
                vmin=vmin,
                vmax=vmax,
                marker="*",
                s=170 if single else 22,
                alpha=1.0 if single else 0.12,
                edgecolors="black" if single else "none",
                linewidths=0.6 if single else 0,
            )
            if not single:
                ax.axhline(seam, color="#888888", lw=0.6, ls="--")
                ax.axvline(seam, color="#888888", lw=0.6, ls="--")
        ax.set_title(titles.get(p, STYLE.get(p, {}).get("label", p)), fontsize=9)
        ax.set_xlim(0, rd)
        ax.set_ylim(rd, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    label = f"region {i}" if kind == "real" else f"synthetic image {i}"
    axes[0].set_ylabel(f"{label}\n({len(tf)} detectable stars)")
    fig.colorbar(sc, ax=axes, shrink=0.85, label="Flux (nmgy)")
    save(fig, cfg, f"{kind}_detections_{i}")


# ----------------------------------------------------------------------------
# comparison with the reference
# ----------------------------------------------------------------------------

DIST = [
    "count_tv",
    "quadrant_tv",
    "seam_tv",
    "flux_w1",
    "map_l1_seam",
    "map_l1_inner",
    "mag_l1",
]


def fig_ratio_to_R(cfg, methods):
    per_run = torch.load(os.path.join(cfg.paths.results, "per_run.pt"))
    regions = sorted({r["region"] for r in per_run if r["method"] == "R"})

    def region_means(m, k):
        out = {}
        for g in regions:
            v = [r[k] for r in per_run if r["method"] == m and r["region"] == g]
            if v:
                out[g] = float(np.mean(v))
        return out

    fig, axes = plt.subplots(
        1, len(DIST), figsize=(2.1 * len(DIST), 0.45 * len(methods) + 1.2), sharey=True
    )
    for ax, k in zip(axes, DIST):
        ref = region_means("R", k)
        for y, m in enumerate(methods):
            rm = region_means(m, k)
            ratios = np.array([rm[g] / ref[g] for g in rm if ref.get(g, 0) > 0])
            if len(ratios) == 0:
                continue
            s = STYLE[m]
            jitter = np.linspace(-0.18, 0.18, len(ratios))
            ax.scatter(ratios, y + jitter, s=9, color=s["color"], alpha=0.55, lw=0)
            ax.scatter(
                [np.median(ratios)], [y], s=50, color=s["color"], marker="|", lw=2.5
            )
        ax.axvline(1, color="#888888", lw=0.8)
        ax.axvline(2, color="#888888", lw=0.8, ls="--")
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
        )
        ax.set_title(k, fontsize=8)
        ax.set_xlabel("ratio to R")
    axes[0].set_yticks(range(len(methods)))
    axes[0].set_yticklabels([STYLE[m]["label"] for m in methods], fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Distance to the pooled reference / R's own distance, per region "
        "(dots: regions, bar: median; dashed: 2x)",
        y=1.03,
    )
    save(fig, cfg, "ratio_to_R")


def fig_cost_accuracy(cfg, methods):
    per_run = torch.load(os.path.join(cfg.paths.results, "per_run.pt"))
    from analyze import summarize_real

    rows = {r["method"]: r for r in summarize_real(per_run)}
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for m in methods:
        if m not in rows:
            continue
        s = STYLE[m]
        secs = [r["seconds"] for r in per_run if r["method"] == m]
        ax.errorbar(
            np.median(secs),
            rows[m]["max_ratio_to_R"],
            xerr=[
                [np.median(secs) - np.quantile(secs, 0.1)],
                [np.quantile(secs, 0.9) - np.median(secs)],
            ],
            color=s["color"],
            marker=s["marker"],
            ms=7,
            lw=1,
            label=s["label"],
        )
    ax.axhline(2, color="#888888", ls="--", lw=0.8)
    ax.axhline(1, color="#888888", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Runtime per 16x16 region (s; median, 10-90% range)")
    ax.set_ylabel("Max ratio to R over 7 distances")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(left=0)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8)
    save(fig, cfg, "cost_accuracy")


def fig_seam_counts(cfg, methods, rd, region=9):
    seeds = list(cfg.seeds)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for m in methods:
        runs = [load(cfg, m, f"real{region}", s) for s in seeds]
        runs = [r for r in runs if r is not None]
        if not runs:
            continue
        p = Posterior(runs, rd, rd / 2)
        c = torch.bincount(p.seam_count)
        x = np.arange(len(c))
        s = STYLE[m]
        ax.plot(
            x,
            (c / c.sum()).numpy(),
            color=s["color"],
            marker=s["marker"],
            ls=s["ls"],
            label=f"{s['label']} ({len(runs)} seeds)",
        )
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("Detections within 2 px of a seam")
    ax.set_ylabel("Posterior probability")
    ax.set_title(f"Most crowded region (region {region})")
    ax.legend(fontsize=8)
    save(fig, cfg, "seam_counts")


def main():
    cfg = load_config()
    params = load_params(cfg)
    rd = cfg.layout.region_dim
    synth = available(cfg, MAIN, "synth")
    real = available(cfg, MAIN, "real")
    print("synthetic:", synth, " real:", real)
    fig_confmat(cfg, params, synth + ["SEP"], rd)
    fig_flux_coverage(cfg, params, synth, rd)
    best = [m for m in ("Cw4", "Cw2", "Cw0") if m in synth][:1]
    fig_flux_intervals(cfg, params, ["R"] + best, rd)
    fig_sbc(cfg, params, synth, rd)
    for kind, ms in (("synth", synth), ("real", real)):
        fig_matching(cfg, params, kind, ms + ["SEP"])
        fig_clf(cfg, params, kind, ms + ["SEP"])
    fig_maps(cfg, params, real, rd)
    for i in (0, 5, 8):
        fig_detections(cfg, params, "real", i, real + ["SEP"])
    true_count, _ = truth_summaries(cfg, params, "synth")
    med = int(torch.argsort(true_count)[len(true_count) // 2])  # median count
    for i in (med, int(true_count.argmax())):
        fig_detections(cfg, params, "synth", i, synth + ["SEP"])
    comp = [
        m
        for m in [
            "R20",
            "D",
            "Cw0",
            "Cw2",
            "Cw4",
            "Cw2r6",
            "D0",
            "legacy/C4",
            "legacy/C8",
        ]
    ]
    fig_ratio_to_R(cfg, comp)
    fig_cost_accuracy(cfg, ["R"] + comp)
    fig_seam_counts(
        cfg, ["R"] + [m for m in ("D", "Cw0", "Cw2", "Cw4") if m in real], rd
    )


if __name__ == "__main__":
    main()
