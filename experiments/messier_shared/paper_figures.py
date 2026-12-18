#!/usr/bin/env python
"""Manuscript figures under the final model that the scoring scripts do not
draw: detection maps without titles and the appendix figures.

    paper_figures.py main        <cluster>_synth_* and <cluster>_target_* (counts, coverage, matching,
                                 magbins), redrawn by the scoring scripts
    paper_figures.py maps        <cluster>_synth_map.png, <cluster>_target_map.png
    paper_figures.py field       <cluster>_field.png (the SDSS frame with the Hubble
                                 coverage, the target and the masked pixels)
    paper_figures.py settings    <cluster>_appdx_settings.png (image padding and
                                 sweeps at the final particle split)
    paper_figures.py tiling      <cluster>_appdx_tiling.png (the padding study)
    paper_figures.py priorpred   <cluster>_appdx_priorpred.png (target against images
                                 simulated from the fitted model and prior)
    paper_figures.py fluxprior   <cluster>_appdx_fluxprior.png
    paper_figures.py conversion PKL   <cluster>_appdx_conversion.png, from the stars of the
                                 colour-law fit (fit_pixel_model.py's selection,
                                 saved by a rerun of that fit:
                                 results/analysis/colour_law_stars.pkl)

Everything is written to results/figures/manuscript/ under the manuscript's
file names; nothing is copied into the manuscript folder here.
"""

import argparse
import json
import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared import fit_local as flo  # noqa: E402
from messier_shared import score_runs as me  # noqa: E402
from messier_shared import study  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402
from messier_shared import truth  # noqa: E402
from messier_shared.common import load_params, make_pixel_model, render_catalog  # noqa: E402

HERE = cluster.root()  # the cluster's folder (run from it, or set SMCDET_CLUSTER)
SHARED = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "results", "figures", "manuscript")
NAME = cluster.field().NAME  # "M71"; figure files are named m71_*
TAG = NAME.lower()
from messier_shared.study import OFFICIAL as CONFIG  # noqa: E402
from messier_shared.study import PARAMS, SYNTHETIC, TARGET_DATA  # noqa: E402

INK, GREY, BLUE, ORANGE = "#33373d", "#666666", "#2f6fb0", "#c8642a"
TILE = 16


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=GREY, labelsize=8)


def _stretch(d, rects):
    """(level, scale, top) of the arcsinh stretch: one for all rects of a
    figure, so that equal counts look the same in every panel."""
    img = d["image"].double().numpy()
    override = d.get("params_override") or {}
    level = float(override.get("background", np.median(img)))
    scale = 3 * np.sqrt(max(level, 1.0))
    pix = np.concatenate([img[r0:r1, c0:c1].ravel() for r0, r1, c0, c1 in rects])
    return level, scale, np.arcsinh(np.quantile(pix - level, 0.999) / scale)


def _on_image(ax, d, rect, stretch=None):
    """The image inside rect (rows r0:r1, columns c0:c1 of the dataset) in
    grey with an arcsinh stretch (default: the rect's own), without axes."""
    r0, r1, c0, c1 = rect
    img = d["image"].double().numpy()
    level, scale, top = _stretch(d, [rect]) if stretch is None else stretch
    ax.imshow(np.arcsinh((img[r0:r1, c0:c1] - level) / scale), cmap="gray", vmin=-1.0, vmax=top, extent=(c0, c1, r1, r0), interpolation="nearest")  # fmt: skip
    ax.set_xlim(c0, c1)
    ax.set_ylim(r1, r0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def _pick_catalogs(o, num, seed=0, distinct_histories=False):
    """Indices of num catalogs at random (fixed seed). With
    distinct_histories, from num different histories: catalog n belongs to
    history n // M (smcdet.checkerboard keeps a history's M particles
    together), and catalogs of one history share the tiles of earlier colours."""
    gen = torch.Generator().manual_seed(seed)
    n = o["num_catalogs"]
    if not distinct_histories:
        return torch.randperm(n, generator=gen)[:num]
    M = int(o["config"]["per_group"])
    hist = torch.randperm(n // M, generator=gen)[:num]
    return hist * M + torch.randint(0, M, (num,), generator=gen)


FADE_GAMMA = 1.5


def _fade_cmap(name="Wistia", gamma=FADE_GAMMA, start=0.3):
    """The upper part of a colour map (yellow to orange for Wistia) with an
    alpha channel: opaque at the top of the scale, transparent at the faint
    limit (alpha = t ** gamma, t the position on the logarithmic flux scale)."""
    from matplotlib.colors import ListedColormap

    rgba = plt.get_cmap(name)(np.linspace(start, 1, 256))
    rgba[:, 3] = np.linspace(0, 1, 256) ** gamma
    return ListedColormap(rgba)


def detection_map(run, path, rects=None, num_catalogs=300, width=11.0, row_labels=None, style="overlay", seed=0):  # fmt: skip
    """Detections on the image, one row per rectangle, with the catalog's
    stars and posterior catalogs as star markers coloured and sized by flux on
    one logarithmic scale.

    style:
      "overlay"  the catalog (left) and the sources of num_catalogs posterior
                 catalogs (right, translucent)
      "fade"     the same, but the colour map also sets the opacity: opaque at
                 the top of the scale, transparent at the faint limit. The
                 catalog's stars have the colour bar's opacity; each posterior
                 source has it times the overlay's opacity (as in "overlay")
      "samples"  the catalog and three posterior catalogs, each on its own
                 panel and opaque, drawn at random from three different
                 histories; a figure of one rectangle is two by two, of
                 several one row of four per rectangle
    rects: rows and columns of the dataset (default the whole image); they
    must have one shape. Marker sizes follow the number of stars shown."""
    from matplotlib.colors import LogNorm

    o, d = me.load(run)
    o = me.with_truth(o, d, "law")
    H, W = o["shape"]
    rects = [(0, H, 0, W)] if rects is None else [tuple(r) for r in rects]
    assert len({(r[1] - r[0], r[3] - r[2]) for r in rects}) == 1, rects
    assert all(0 <= r[0] < r[1] <= H and 0 <= r[2] < r[3] <= W for r in rects), rects
    norm = LogNorm(vmin=float(d["flux_lower_r"]), vmax=float(o["true_fluxes"].quantile(0.99)), clip=True)  # fmt: skip
    cat = o["cat"].long()
    samples = style == "samples"
    chosen = _pick_catalogs(o, 3 if samples else num_catalogs, seed, distinct_histories=samples)  # fmt: skip

    def inside(locs, r):
        return (locs[:, 0] >= r[0]) & (locs[:, 0] < r[1]) & (locs[:, 1] >= r[2]) & (locs[:, 1] < r[3])  # fmt: skip

    h, w = rects[0][1] - rects[0][0], rects[0][3] - rects[0][2]
    if samples:  # the catalog, then the three samples, in every row
        nr, nc = len(rects), 4
    else:
        nr, nc = len(rects), 2
    panel = width / nc
    fig, axes = plt.subplots(nr, nc, figsize=(width, panel * nr * h / w * 0.94 + 0.3 + 0.25 * samples * nr), constrained_layout=True, squeeze=False)  # fmt: skip
    # marker areas (points^2) from the room each star has in a panel
    room = (panel * 72) ** 2 / max(max(int(inside(o["true_locs"], r).sum()) for r in rects), 1)  # fmt: skip
    star = float(np.clip((0.10 if samples else 0.30) * room, 14, 110))
    lo, hi = np.log(norm.vmin), np.log(norm.vmax)
    cmap = _fade_cmap() if style == "fade" else plt.get_cmap("Wistia")

    def grow(flux):
        """Marker area relative to the base: 0.4 at the faint limit, 2.5 at
        the top of the colour scale, linear in log flux between."""
        t = ((torch.log(flux.double().clamp(min=1e-12)) - lo) / (hi - lo)).clamp(0, 1)
        return 0.4 + 2.1 * t

    def draw(ax, locs, flux, **kw):
        return ax.scatter(locs[:, 1], locs[:, 0], c=flux, cmap=cmap, norm=norm, s=star * grow(flux), marker="*", **kw)  # fmt: skip

    def draw_faded(ax, locs, flux, alpha):
        """Each source at the colour bar's opacity times alpha."""
        rgba = cmap(norm(flux.numpy()))
        rgba[:, 3] *= alpha
        ax.scatter(locs[:, 1], locs[:, 0], c=rgba, s=star * grow(flux), marker="*", linewidths=0, rasterized=True)  # fmt: skip

    truth_name = "Hubble catalog" if d.get("world") is None else "True catalog"
    edge = dict(edgecolors="black", linewidths=0.5)
    stretch = _stretch(d, rects) if samples else None
    if samples:
        cells = list(axes)
        for row, r in zip(cells, rects):
            for ax in row:
                _on_image(ax, d, r, stretch)
            k = inside(o["true_locs"], r)
            sc = draw(row[0], o["true_locs"][k], o["true_fluxes"][k], **edge)
            row[0].set_title(f"{truth_name} ({int(k.sum())})", fontsize=10)
            for j, c in enumerate(chosen.tolist()):
                k = (cat == c) & inside(o["locs"], r)
                draw(row[j + 1], o["locs"][k], o["fluxes"][k], **edge)
                row[j + 1].set_title(f"Posterior sample {j + 1} ({int(k.sum())})", fontsize=10)  # fmt: skip
        if row_labels is not None:
            for row, label in zip(cells, row_labels, strict=True):
                row[0].set_ylabel(label, fontsize=11)
    else:
        pick = torch.zeros(o["num_catalogs"], dtype=torch.bool)
        pick[chosen] = True
        pick = pick[cat]
        alpha = float(np.clip(room / 10000, 0.015, 0.04))  # fainter where denser
        for (left, right), r in zip(axes, rects):
            _on_image(left, d, r)
            _on_image(right, d, r)
            k = inside(o["true_locs"], r)
            if style == "fade":
                sc = draw(left, o["true_locs"][k], o["true_fluxes"][k], linewidths=0)
                k = pick & inside(o["locs"], r)
                draw_faded(right, o["locs"][k], o["fluxes"][k], 1.5 * alpha)
            else:
                sc = draw(left, o["true_locs"][k], o["true_fluxes"][k], **edge)
                k = pick & inside(o["locs"], r)
                draw(right, o["locs"][k], o["fluxes"][k], alpha=alpha, linewidths=0, rasterized=True)  # fmt: skip
        axes[0, 0].set_title(truth_name, fontsize=11)
        axes[0, 1].set_title(f"{num_catalogs} posterior catalogs", fontsize=11)
        if row_labels is not None:
            for (left, _), label in zip(axes, row_labels, strict=True):
                left.set_ylabel(label, fontsize=11)
    cb = fig.colorbar(sc, ax=axes.ravel().tolist(), fraction=0.025, pad=0.01, shrink=0.8)  # fmt: skip
    cb.set_label("flux (nanomaggies)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    if style == "fade":  # the opacity shows against the image's dark background
        cb.ax.set_facecolor("#3c3c3c")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def random_cutouts(run, size=16, num=3, seed=0):
    """num size x size squares of a run's image at random (fixed seed), with
    no masked pixel and no overlap: (rects in the image's rows and columns,
    labels in the frame's rows and columns, or the image's for a synthetic one)."""
    o, d = me.load(run)
    H, W = o["shape"]
    valid = d["valid"].numpy() if "valid" in d else np.ones((H, W), bool)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(10000):
        a, b = int(rng.integers(0, H - size + 1)), int(rng.integers(0, W - size + 1))
        r = (a, a + size, b, b + size)
        if valid[r[0] : r[1], r[2] : r[3]].all() and all(abs(a - q[0]) >= size or abs(b - q[2]) >= size for q in out):  # fmt: skip
            out.append(r)
        if len(out) == num:
            break
    assert len(out) == num, "too few unmasked squares"
    out.sort()
    r0, c0 = (d["rect"][0], d["rect"][2]) if d.get("rect") is not None else (0, 0)
    labels = [f"rows {a + r0}-{b + r0}\ncols {c + c0}-{e + c0}" for a, b, c, e in out]
    return out, labels


def cutout_maps(runs, out, size=16, num=3, seed=0):
    """Detection maps ("samples" style) of num random size x size cutouts of
    each named run: runs is a list of (run, figure name)."""
    for run, name in runs:
        rects, labels = random_cutouts(run, size, num, seed)
        path = os.path.join(out, f"{name}_cutouts.png")
        detection_map(run, path, rects, row_labels=labels, style="samples")
        print("wrote", path, rects)


def maps(synthetic_image=0):
    """<cluster>_synth_map.png and <cluster>_target_map.png: three random
    16 x 16 cutouts of synthetic image synthetic_image and of the target (no
    masked pixel), each with the catalog and three posterior catalogs drawn
    from three different histories (detection_map, style "samples")."""
    synth = f"{TAG}_synth_map"
    for run, name in ((f"{SYNTHETIC}_{synthetic_image}_{CONFIG}_s0", synth), (f"{TARGET_DATA}_{CONFIG}_s0", f"{TAG}_target_map")):  # fmt: skip
        if not os.path.exists(cluster.results("runs", run + ".pt")):
            print("no run yet for", name)
            continue
        rects, labels = random_cutouts(run)
        detection_map(run, os.path.join(FIGS, f"{name}.png"), rects, row_labels=labels, style="samples")  # fmt: skip
        print("wrote", name, rects)


def tiling():
    from messier_shared import padding_study as ps

    ps.table(figure=True, paper=os.path.join(FIGS, f"{TAG}_appdx_tiling.png"))


def settings():
    from messier_shared import padding_study as ps

    ps.use("settings")
    ps.table(figure=True, paper=os.path.join(FIGS, f"{TAG}_appdx_settings.png"))


def main_figures():
    """The figures the scoring scripts draw, redrawn for the paper's
    configuration and written under the manuscript's names."""
    import shutil
    import subprocess

    from messier_shared import padding_study as ps

    ps.use("final")
    ps.score(CONFIG)  # from the cache of per-image metrics; redraws
    tag = TARGET_DATA
    subprocess.run([sys.executable, os.path.join(SHARED, "real_eval.py"), f"{TARGET_DATA}_{CONFIG}_s0", "--name", f"{tag}_law", "--truth", "law", "--no-maps"], check=True)  # fmt: skip
    for kind in ("counts", "coverage", "matching", "magbins"):
        shutil.copyfile(os.path.join(HERE, "results", "figures", SYNTHETIC, f"ms_{CONFIG}_{kind}.png"), os.path.join(FIGS, f"{TAG}_synth_{kind}.png"))  # fmt: skip
        shutil.copyfile(os.path.join(HERE, "results", "figures", "real", f"ms_{tag}_law_{kind}.png"), os.path.join(FIGS, f"{TAG}_target_{kind}.png"))  # fmt: skip
    print(
        f"wrote {TAG}_synth_* and {TAG}_target_* (counts, coverage, matching, magbins)"
    )


def field_figure(margin=40):
    """The SDSS frame with the Hubble catalog's coverage and the target, and
    a closer view of the target's surroundings with the masked pixels."""
    from matplotlib.patches import Polygon, Rectangle
    from scipy.spatial import ConvexHull

    from messier_shared import common, sdss
    from messier_shared import regions as rg

    F = cluster.field()
    frame = sdss.load_frame()
    img = frame["counts"] - frame["sky"]
    R, C = img.shape
    masked = rg.masked(sdss.load_fpm("SATUR"), sdss.load_fpm("INTERP") | sdss.load_fpm("CR"))  # fmt: skip
    locs, _, _ = common.hubble_catalog()
    hull = locs[ConvexHull(locs).vertices][:, ::-1]  # (col, row)
    r0, r1, c0, c1 = F.TARGET
    view = (max(r0 - margin, 0), min(r1 + margin, R), max(c0 - margin, 0), min(c1 + margin, C))  # fmt: skip
    ratio = (view[3] - view[2]) / (view[1] - view[0])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 10.5 / (C / R + ratio) * 1.02), width_ratios=[C / R, ratio], layout="constrained")  # fmt: skip
    sd = float(np.median(np.abs(img - np.median(img)))) * 1.4826
    for ax, (a, b, c, d) in zip(axes, ((0, R, 0, C), view)):
        ax.imshow(np.arcsinh(img / (3 * sd)), cmap="gray", vmin=-0.7, vmax=6, extent=(0, C, R, 0), interpolation="nearest")  # fmt: skip
        ax.add_patch(Polygon(hull, fill=False, ec="#e34948", lw=1.8, clip_on=True))
        ax.add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec="#4aa3ff", lw=1.8))  # fmt: skip
        ax.set_xlim(c, d)
        ax.set_ylim(b, a)
        ax.set_xlabel("column (pixels)", fontsize=9, color=INK)
        ax.tick_params(labelsize=8, colors=GREY)
    axes[0].set_ylabel("row (pixels)", fontsize=9, color=INK)
    shade = np.zeros((R, C, 4))
    shade[masked] = (0.93, 0.63, 0.0, 0.45)
    axes[1].imshow(shade, extent=(0, C, R, 0), interpolation="nearest")
    axes[1].set_xlim(view[2], view[3])
    axes[1].set_ylim(view[1], view[0])
    e = getattr(F, "EARLIER_REGION", None)
    if e is not None:
        axes[1].add_patch(Rectangle((e[2], e[0]), e[3] - e[2], e[1] - e[0], fill=False, ec="#ffe14a", lw=1.6, ls="--"))  # fmt: skip
    fig.savefig(os.path.join(FIGS, f"{TAG}_field.png"), dpi=170)
    print(f"wrote {TAG}_field; masked fraction of the target {masked[r0:r1, c0:c1].mean():.4f}")  # fmt: skip


def tiles(x):
    H, W = x.shape
    return x.reshape(H // TILE, TILE, W // TILE, TILE).permute(0, 2, 1, 3).reshape(-1, TILE * TILE)  # fmt: skip


def tile_sums(locs, values, shape):
    H, W = shape
    locs = np.asarray(locs)
    ins = (locs[:, 0] >= 0) & (locs[:, 0] < H) & (locs[:, 1] >= 0) & (locs[:, 1] < W)
    i = (locs[ins, 0] // TILE).astype(int) * (W // TILE) + (locs[ins, 1] // TILE).astype(int)  # fmt: skip
    return np.bincount(i, weights=np.asarray(values)[ins], minlength=(H // TILE) * (W // TILE))  # fmt: skip


def residuals(d, params, drop=None):
    """Standardised residuals of a dataset about the image expected for its
    true catalog (stars `drop` are carried by the fixed light)."""
    pm = make_pixel_model({**params, **d.get("params_override", {}), "psf_radius": d["psf_radius"]})  # fmt: skip
    t = d["truths"]["law"]
    keep = np.ones(len(t["flux"]), bool) if drop is None else ~drop
    rate = render_catalog(pm, torch.as_tensor(t["locs"][keep], dtype=torch.float32), torch.as_tensor(t["flux"][keep], dtype=torch.float32), tuple(d["image"].shape)) + d["fixed_light"]  # fmt: skip
    return (d["image"] - rate) / pm.variance(rate).sqrt()


def _prior_image(args):
    """One image simulated from the model and prior for priorpred."""
    seed, shape, frame_row = args
    torch.set_num_threads(1)
    cfg = study.CONFIGS[CONFIG]
    return rd.build_synthetic("", seed, shape=shape, save=False, params_name=PARAMS, slot_density=cfg.get("slot_density", study.SLOT_DENSITY), latent_pad=12, count_prior=cfg.get("count_prior", "binomial"), frame_row=frame_row)  # fmt: skip


def priorpred(num=20, seed=500, workers=8):
    from multiprocessing import get_context

    d = torch.load(os.path.join(rd.OUT, f"{TARGET_DATA}.pt"), map_location="cpu", weights_only=False)  # fmt: skip
    params = load_params(d["params"])
    lim = d["flux_lower_r"]
    image, valid = d["image"], d["valid"]
    H, W = image.shape
    ok = tiles(valid).all(-1).numpy()
    q = torch.tensor([0.1, 0.5, 0.9])
    # the stars the preparation carries in the fixed light (saturated)
    sl, _ = rd.saturated_table(rd.pixel_model())
    t = d["truths"]["law"]
    fr = t["locs"] + np.array([d["rect"][0], d["rect"][2]])
    drop = (np.abs(fr[:, None, :] - sl[None]).max(-1) < 1e-6).any(1)
    # stars below the limit are drawn, unless the background carries their
    # light already (the density term of fit_local.py; M2)
    carried = drop | (t["flux"] < lim) if flo.fixed_slope() != 0 else drop
    real = dict(q=tiles(image)[ok].quantile(q, dim=-1).numpy(), z=residuals(d, params, carried)[valid].numpy())  # fmt: skip
    det = (t["flux"] >= lim) & ~drop
    real["n"] = tile_sums(t["locs"][det], np.ones(det.sum()), (H, W))[ok]
    real["f"] = tile_sums(t["locs"][det], t["flux"][det], (H, W))[ok]
    sim = dict(q=[], z=[], n=[], f=[])
    row = d["rect"][0] if rd.pixel_model().get("psf_row") is not None else None
    jobs = [(seed + k, (H, W), row) for k in range(num)]
    with get_context("spawn").Pool(workers) as pool:
        images = pool.map(_prior_image, jobs, chunksize=1)
    for s in images:
        st = s["truths"]["law"]
        sim["q"].append(tiles(s["image"])[ok].quantile(q, dim=-1).numpy())
        sim["z"].append(residuals(s, params)[valid].numpy())
        dt = st["flux"] >= lim
        sim["n"].append(tile_sums(st["locs"][dt], np.ones(dt.sum()), (H, W))[ok])
        sim["f"].append(tile_sums(st["locs"][dt], st["flux"][dt], (H, W))[ok])
    sim = {k: np.concatenate(v, axis=-1) for k, v in sim.items()}
    rep = dict(tiles=int(ok.sum()), images=num,
               quantile_medians={str(float(qq)): dict(target=float(np.median(real["q"][i])), simulated=float(np.median(sim["q"][i]))) for i, qq in enumerate(q)},
               sources_per_tile=dict(target=float(real["n"].mean()), simulated=float(sim["n"].mean())),
               flux_per_tile_median=dict(target=float(np.median(real["f"])), simulated=float(np.median(sim["f"]))),
               residual_rms=dict(target=float(np.sqrt((real["z"] ** 2).mean())), simulated=float(np.sqrt((sim["z"] ** 2).mean()))),
               residual_gt3=dict(target=float((np.abs(real["z"]) > 3).mean()), simulated=float((np.abs(sim["z"]) > 3).mean())))  # fmt: skip
    print(json.dumps(rep, indent=1))
    with open(os.path.join(FIGS, f"{TAG}_appdx_priorpred.json"), "w") as f:
        json.dump(rep, f, indent=1)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))

    def hist(ax, a, b, bins, xlabel, log=False):
        ax.hist(a, bins=bins, density=True, color=BLUE, alpha=0.55, label="simulated from the model")  # fmt: skip
        ax.hist(b, bins=bins, density=True, histtype="step", color=ORANGE, lw=2, label=f"{NAME} target")  # fmt: skip
        ax.set_xlabel(xlabel, fontsize=9, color=INK)
        ax.set_ylabel("density", fontsize=9, color=INK)
        if log:
            ax.set_yscale("log")
        style(ax)

    for i, qq in enumerate(q.tolist()):
        a, b = np.log10(sim["q"][i]), np.log10(real["q"][i])
        bins = np.linspace(
            min(a.min(), b.min()), max(np.quantile(a, 0.999), b.max()), 31
        )
        hist(axes[0, i], a, b, bins, f"log10 of the {qq:g} quantile of pixel counts in a 16 x 16 tile")  # fmt: skip
    axes[0, 0].legend(frameon=False, fontsize=8)
    bins = np.arange(-0.5, max(sim["n"].max(), real["n"].max()) + 1.5)
    hist(axes[1, 0], sim["n"], real["n"], bins, "stars brighter than magnitude 24 in a 16 x 16 tile")  # fmt: skip
    a, b = np.log10(sim["f"][sim["f"] > 0]), np.log10(real["f"][real["f"] > 0])
    hist(axes[1, 1], a, b, np.linspace(min(a.min(), b.min()), max(a.max(), b.max()), 31), "log10 of the total flux of those stars (nanomaggies)")  # fmt: skip
    ax = axes[1, 2]
    edges = np.linspace(-6, 6, 61)
    mid = (edges[1:] + edges[:-1]) / 2
    ax.hist(sim["z"].clip(-6, 6), bins=edges, density=True, color=BLUE, alpha=0.55, label="simulated image, its own catalog")  # fmt: skip
    ax.hist(real["z"].clip(-6, 6), bins=edges, density=True, histtype="step", color=ORANGE, lw=2, label=f"{NAME} target, Hubble catalog")  # fmt: skip
    ax.plot(mid, np.exp(-(mid**2) / 2) / np.sqrt(2 * np.pi), color=INK, lw=1.2, ls="--", label="standard normal")  # fmt: skip
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 1)
    ax.set_xlabel("standardized pixel residual given the true catalog", fontsize=9, color=INK)  # fmt: skip
    ax.set_ylabel("density", fontsize=9, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower center")
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"{TAG}_appdx_priorpred.png"), dpi=130)
    print(f"wrote {TAG}_appdx_priorpred")


def fluxprior():
    from messier_shared import common
    from messier_shared import fit_prior as fp
    from smcdet.distributions import TruncatedBrokenPareto

    # the field-wide fit; PARAMS has the same flux distribution and another density
    p, used = load_params(cluster.named("PRIOR_PARAMS")), load_params(PARAMS)
    assert all(p[k] == used[k] for k in p if k.startswith("flux_"))
    lower, upper = float(p["flux_lower"]), float(p["flux_upper"])
    locs_h, mags_h, _ = common.hubble_catalog()
    shape = common.frame_shape()
    mask = fp.fit_region_mask(locs_h, mags_h, shape)
    c = truth.catalog("law")
    a, b = np.floor(c["locs"]).astype(int).T
    ok = (a >= 0) & (a < shape[0]) & (b >= 0) & (b < shape[1])
    inreg = np.zeros(len(a), bool)
    inreg[ok] = mask[a[ok], b[ok]]
    f = c["flux"][inreg & (c["flux"] >= lower) & (c["flux"] <= upper)]
    density = len(f) / mask.sum()
    print(f"{len(f)} stars in {mask.sum()} px^2: density {density:.5f} (prior {p['counts_rate']:.5f}); slopes {p['flux_alpha']:.3f} below {p['flux_break']:.1f} nmgy, {p['flux_alpha2']:.3f} above")  # fmt: skip
    assert abs(density - p["counts_rate"]) < 1e-9
    dist = TruncatedBrokenPareto(p["flux_alpha"], lower, upper, p["flux_alpha2"], p["flux_break"])  # fmt: skip
    x = torch.logspace(np.log10(lower), np.log10(upper), 600, dtype=torch.float64)
    pdf = dist.log_prob(x).double().exp().cpu().numpy()
    x = x.cpu().numpy()
    assert abs(np.trapz(pdf, x) - 1) < 5e-3, np.trapz(pdf, x)
    mag = 22.5 - 2.5 * np.log10(x)
    brk = 22.5 - 2.5 * np.log10(p["flux_break"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    ax.loglog(x, pdf, color=BLUE, lw=2)
    ax.axvline(p["flux_break"], color=INK, lw=1, ls=":")
    ax.set_xlabel("flux (nanomaggies)", fontsize=10, color=INK)
    ax.set_ylabel("prior density per nanomaggy", fontsize=10, color=INK)
    style(ax)
    ax = axes[1]
    edges = np.arange(13.5, 24.01, 0.5)
    ax.hist(22.5 - 2.5 * np.log10(f), bins=edges, density=True, color="#c9ccd3", rwidth=0.94, label=f"Hubble stars, converted to $r$ (n = {len(f)})")  # fmt: skip
    ax.plot(mag, pdf * x * np.log(10) / 2.5, color=BLUE, lw=2, label="fitted two-segment power law")  # fmt: skip
    ax.axvline(brk, color=INK, lw=1, ls=":")
    ax.set_xlim(13.5, 24)
    ax.set_ylim(0, 0.2)
    ax.set_xlabel("$r$-band magnitude (dimmer to the right)", fontsize=10, color=INK)
    ax.set_ylabel("density per magnitude", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"{TAG}_appdx_fluxprior.png"), dpi=130)
    print(
        f"wrote {TAG}_appdx_fluxprior (break at {p['flux_break']:.1f} nmgy, magnitude {brk:.2f})"
    )


def conversion(pkl):
    S = pickle.load(open(pkl, "rb"))
    L = truth.law()
    dm, col, V = S["dm"], S["col"], S["V"]
    # The stars come from a rerun of the fit (the original did not save them),
    # started from the previous pass's law as the original was; it reproduces
    # the saved law to the fourth decimal, not exactly. The line drawn is the
    # saved law.
    assert len(dm) == L["n"], (len(dm), L["n"])
    assert abs(S["coef"][0] - L["slope"]) < 2e-4 and abs(S["coef"][1] - L["intercept"]) < 2e-4, (S["coef"], L)  # fmt: skip
    print(f"rerun law {S['coef'][1]:.5f} + {S['coef'][0]:.5f} (V - I); saved law {L['intercept']:.5f} + {L['slope']:.5f} (V - I)")  # fmt: skip
    res = dm - (L["intercept"] + L["slope"] * col)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    ax.scatter(col, dm, s=9, color=BLUE, alpha=0.6, linewidths=0, label=f"isolated stars (n = {len(dm)})")  # fmt: skip
    xs = np.array(L["colour_range"])
    ax.plot(xs, L["intercept"] + L["slope"] * xs, color=INK, lw=1.8, label="fitted linear relation")  # fmt: skip
    xc = np.array([L["cap"], xs[1]])
    ax.plot(xc, L["intercept"] + L["slope"] * np.array([L["cap"], L["cap"]]), color=ORANGE, lw=1.8, ls="--", label=f"second version: constant beyond $V - I$ = {L['cap']}")  # fmt: skip
    ax.set_xlabel("$V - I$ (Hubble catalog)", fontsize=10, color=INK)
    ax.set_ylabel("$r$ measured on the SDSS image $-$ $V$", fontsize=10, color=INK)
    ax.set_ylim(np.quantile(dm, 0.005) - 0.1, np.quantile(dm, 0.995) + 0.1)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    style(ax)
    ax = axes[1]
    ax.scatter(V, res, s=9, color=BLUE, alpha=0.6, linewidths=0)
    ax.axhline(0, color=INK, lw=1)
    ax.set_ylim(-0.5, 0.5)
    ax.set_xlabel("$V$ (Hubble catalog)", fontsize=10, color=INK)
    ax.set_ylabel(
        "residual from the fitted relation (magnitudes)", fontsize=10, color=INK
    )
    style(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"{TAG}_appdx_conversion.png"), dpi=130)
    out = int(((res < -0.5) | (res > 0.5)).sum())
    print(f"wrote {TAG}_appdx_conversion: {len(dm)} stars, r - V = {L['intercept']:.4f} + {L['slope']:.4f} (V - I); {out} residuals beyond the plotted range")  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["main", "maps", "field", "tiling", "settings", "priorpred", "fluxprior", "conversion"])  # fmt: skip
    ap.add_argument("pkl", nargs="?")
    ap.add_argument("--num", type=int, default=20)
    args = ap.parse_args()
    os.makedirs(FIGS, exist_ok=True)
    torch.set_num_threads(4)
    if args.what == "main":
        main_figures()
    elif args.what == "settings":
        settings()
    elif args.what == "maps":
        maps()
    elif args.what == "field":
        field_figure()
    elif args.what == "tiling":
        tiling()
    elif args.what == "priorpred":
        priorpred(args.num)
    elif args.what == "fluxprior":
        fluxprior()
    else:
        conversion(args.pkl)


if __name__ == "__main__":
    main()
