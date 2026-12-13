#!/usr/bin/env python
"""Predictive checks of the new model on development regions and benchmark
chunks (never the target).

    predictive.py posterior RUN [RUN ...] [--num 100] [--name NAME]
    predictive.py prior [--num 4]

posterior: for `num` posterior catalogs of each run (results/misspec_runs),
the image the model expects (catalog sources, fixed light, background) and
one replicate image drawn from the model's noise about it. Compared on
unmasked pixels:
  1. standardised residuals of the observed image about each catalog's
     expected image (standard normal for the replicates by construction):
     mean, robust sd, rms, tails;
  2. the same by the brightness of the modelled star light, in units of the
     sky noise (is the noise term right where stars are bright?);
  3. correlation of residuals between neighbouring pixels (0 for the
     replicates; errors of the PSF or unmodelled sources make it positive);
  4. per 16 x 16 tile, posterior predictive p-values (the fraction of
     catalogs whose replicate exceeds the observed image) of the 0.1, 0.5 and
     0.9 quantiles of pixel intensity and of the sum of squared residuals:
     uniform if the model reproduces the data; reported as the fraction of
     tiles with p < 0.05 or p > 0.95 (nominal 0.10) and the mean p.
A posterior catalog differs from the truth, so even under a correct model the
observed residuals about it are slightly wider than the replicates' and
slightly correlated: the benchmark chunks (dev_benchmark.py) and synthetic
images, where the model is right, give the reference.

prior: 0.1 / 0.5 / 0.9 quantiles of pixel intensity within 16 x 16 tiles,
each real development region against images of the same size simulated from
the final prior (40 slots per tile, out to 12 pixels).

Writes results/figures/predictive/ and results/misspec/predictive/.
"""

import argparse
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

from messier_shared import misspec_eval as me  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402
from messier_shared.common import load_params, make_pixel_model, render_catalog  # noqa: E402
from realism import QS, TILE, ks, tiles  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "misspec", "predictive")
FIGS = os.path.join(HERE, "results", "figures", "predictive")
INK, GREY, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
LIGHT_EDGES = (0.0, 5.0, 20.0, 100.0, 500.0, float("inf"))  # star light / sky noise


def zstats(z):
    mad = 1.4826 * (z - z.median()).abs().median().item()
    return dict(mean=z.mean().item(), robust_sd=mad, rms=(z**2).mean().sqrt().item(), frac_gt3=(z.abs() > 3).float().mean().item(), frac_gt5=(z.abs() > 5).float().mean().item())  # fmt: skip


def neighbour_corr(z, valid):
    """Correlation of z between horizontally and vertically adjacent unmasked
    pixels, [num] for z [num, H, W]."""
    out = []
    for a, b, m in (
        (z[:, :, 1:], z[:, :, :-1], valid[:, 1:] & valid[:, :-1]),
        (z[:, 1:], z[:, :-1], valid[1:] & valid[:-1]),
    ):
        x, y = a[:, m], b[:, m]
        x, y = x - x.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
        out.append((x * y).sum(1) / (x.square().sum(1) * y.square().sum(1)).sqrt())
    return (out[0] + out[1]) / 2


def posterior_one(run, num, seed=0):
    o, d = me.load(run)
    params = dict(load_params(d["params"]), **d.get("params_override", {}))
    pm = make_pixel_model({**params, "psf_radius": d["psf_radius"]})
    image, valid, fixed = d["image"].cpu(), d["valid"].cpu(), d["fixed_light"].cpu()
    H, W = image.shape
    gen = torch.Generator().manual_seed(seed)
    pick = torch.randperm(o["num_catalogs"], generator=gen)[:num]
    cat = o["cat"].long()
    rates = []
    for c in pick.tolist():
        m = cat == c
        rates.append(render_catalog(pm, o["locs"][m], o["fluxes"][m], (H, W)) + fixed)
    rate = torch.stack(rates)  # [num, H, W]
    sd = pm.variance(rate).sqrt()
    rep = rate + sd * torch.randn(rate.shape, generator=gen)
    z_obs, z_rep = (image - rate) / sd, (rep - rate) / sd
    sky_sd = float(pm.variance(torch.tensor(float(pm.background))).sqrt())
    light = (rate - fixed - pm.background) / sky_sd
    res = dict(run=run, shape=(H, W), num=len(pick), valid=float(valid.float().mean()))
    res["residuals"] = dict(observed=zstats(z_obs[:, valid]), replicate=zstats(z_rep[:, valid]))  # fmt: skip
    res["by_light"] = {}
    for lo, hi in zip(LIGHT_EDGES[:-1], LIGHT_EDGES[1:]):
        m = valid[None] & (light >= lo) & (light < hi)
        if m.sum() > 0:
            res["by_light"][f"{lo:g}-{hi:g}"] = dict(pixels=float(m.sum()) / len(pick), observed_rms=(z_obs[m] ** 2).mean().sqrt().item(), observed_mean=z_obs[m].mean().item(), replicate_rms=(z_rep[m] ** 2).mean().sqrt().item())  # fmt: skip
    co, cr = neighbour_corr(z_obs, valid), neighbour_corr(z_rep, valid)
    res["neighbour_corr"] = dict(observed=co.mean().item(), replicate=cr.mean().item(), replicate_sd=cr.std().item())  # fmt: skip
    # --- per-tile posterior predictive p-values
    h, w = H // TILE * TILE, W // TILE * TILE
    tv = tiles(valid[:h, :w])
    full = tv.all(-1)  # quantiles: tiles without masked pixels
    part = tv.float().mean(-1) >= 0.5  # squared residuals: at least half unmasked
    q = torch.tensor(QS)
    pv = {}
    obs_q = tiles(image[:h, :w])[full].quantile(q, dim=-1)  # [3, T]
    rep_q = torch.stack([tiles(r[:h, :w])[full].quantile(q, dim=-1) for r in rep])
    for k, qq in enumerate(QS):
        pv[f"quantile {qq}"] = (rep_q[:, k] > obs_q[k]).float().mean(0)
    tvf = tv[part].float()
    so = torch.stack([(tiles(z[:h, :w])[part] ** 2 * tvf).sum(-1) for z in z_obs])
    sr = torch.stack([(tiles(z[:h, :w])[part] ** 2 * tvf).sum(-1) for z in z_rep])
    pv["squared residuals"] = (sr > so).float().mean(0)
    res["tiles"] = dict(unmasked=int(full.sum()), half_unmasked=int(part.sum()))
    res["pvalues"] = {k: dict(extreme=((v < 0.05) | (v > 0.95)).float().mean().item(), low=(v < 0.05).float().mean().item(), high=(v > 0.95).float().mean().item(), mean=v.mean().item()) for k, v in pv.items()}  # fmt: skip
    keep = dict(image=image, valid=valid, rate=rate[0], rep=rep[0], z_mean=z_obs.mean(0), z_obs=z_obs[:, valid].flatten(), z_rep=z_rep[:, valid].flatten(), pv=pv)  # fmt: skip
    return res, keep


def pool(results):
    """Pixel- and tile-weighted pooling of several runs' summaries."""

    def wavg(get, weight):
        w = np.array([weight(r) for r in results], float)
        return float((np.array([get(r) for r in results]) * w).sum() / w.sum())

    px = lambda r: r["valid"] * r["shape"][0] * r["shape"][1]  # noqa: E731
    out = dict(runs=[r["run"] for r in results], residuals={}, pvalues={})
    for kind in ("observed", "replicate"):
        out["residuals"][kind] = dict(
            mean=wavg(lambda r: r["residuals"][kind]["mean"], px),
            rms=wavg(lambda r: r["residuals"][kind]["rms"] ** 2, px) ** 0.5,
            robust_sd=wavg(lambda r: r["residuals"][kind]["robust_sd"], px),
            frac_gt3=wavg(lambda r: r["residuals"][kind]["frac_gt3"], px),
            frac_gt5=wavg(lambda r: r["residuals"][kind]["frac_gt5"], px),
        )
    out["neighbour_corr"] = {k: wavg(lambda r: r["neighbour_corr"][k], px) for k in ("observed", "replicate")}  # fmt: skip
    out["by_light"] = {}
    for b in [f"{lo:g}-{hi:g}" for lo, hi in zip(LIGHT_EDGES[:-1], LIGHT_EDGES[1:])]:
        rs = [r for r in results if b in r["by_light"]]
        if not rs:
            continue
        w = np.array([r["by_light"][b]["pixels"] for r in rs])
        out["by_light"][b] = dict(pixels=float(w.sum()), observed_rms=float(((np.array([r["by_light"][b]["observed_rms"] for r in rs]) ** 2 * w).sum() / w.sum()) ** 0.5), observed_mean=float((np.array([r["by_light"][b]["observed_mean"] for r in rs]) * w).sum() / w.sum()), replicate_rms=float(((np.array([r["by_light"][b]["replicate_rms"] for r in rs]) ** 2 * w).sum() / w.sum()) ** 0.5))  # fmt: skip
    for k in results[0]["pvalues"]:
        tw = (lambda r: r["tiles"]["half_unmasked"]) if k == "squared residuals" else (lambda r: r["tiles"]["unmasked"])  # fmt: skip
        out["pvalues"][k] = {s: wavg(lambda r: r["pvalues"][k][s], tw) for s in ("extreme", "low", "high", "mean")}  # fmt: skip
    return out


def show(tag, r):
    a, b = r["residuals"]["observed"], r["residuals"]["replicate"]
    print(f"=== {tag}")
    print(f"  residuals, observed : mean {a['mean']:+.3f}, robust sd {a['robust_sd']:.3f}, rms {a['rms']:.3f}, |z|>3 {a['frac_gt3']:.4f}, |z|>5 {a['frac_gt5']:.5f}")  # fmt: skip
    print(f"  residuals, replicate: mean {b['mean']:+.3f}, robust sd {b['robust_sd']:.3f}, rms {b['rms']:.3f}, |z|>3 {b['frac_gt3']:.4f}, |z|>5 {b['frac_gt5']:.5f}")  # fmt: skip
    print("  by modelled star light / sky noise: " + "; ".join(f"[{k}) {v['pixels']:.0f} px: observed rms {v['observed_rms']:.3f} (mean {v['observed_mean']:+.3f}), replicate {v['replicate_rms']:.3f}" for k, v in r["by_light"].items()))  # fmt: skip
    print(f"  neighbour correlation: observed {r['neighbour_corr']['observed']:+.4f}, replicate {r['neighbour_corr']['replicate']:+.4f}")  # fmt: skip
    print("  tile p-values (extreme: nominal 0.10; mean: nominal 0.5): " + "; ".join(f"{k}: extreme {v['extreme']:.3f} (low {v['low']:.3f}, high {v['high']:.3f}), mean {v['mean']:.3f}" for k, v in r["pvalues"].items()))  # fmt: skip


def figure(tag, keeps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    ax = axes[0]
    edges = np.linspace(-8, 8, 81)
    mid = (edges[1:] + edges[:-1]) / 2
    for key, c, lab in (("z_rep", BLUE, "replicate images"), ("z_obs", ORANGE, "observed image")):  # fmt: skip
        z = torch.cat([k[key] for k in keeps]).numpy().clip(-8, 8)
        hh, _ = np.histogram(z, edges, density=True)
        ax.step(mid, hh.clip(1e-7), where="mid", color=c, lw=2, label=lab)
    ax.plot(mid, np.exp(-(mid**2) / 2) / np.sqrt(2 * np.pi), color=GREY, lw=1.5, ls="--", label="standard normal")  # fmt: skip
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1)
    ax.set_xlabel("standardised residual about a posterior catalog's expected image (clipped at 8)", color=GREY, fontsize=8)  # fmt: skip
    ax.set_ylabel("density", color=GREY, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower center")
    for ax, names in ((axes[1], [f"quantile {q}" for q in QS]), (axes[2], ["squared residuals"])):  # fmt: skip
        for name, c in zip(names, (BLUE, INK, ORANGE)):
            p = np.sort(torch.cat([k["pv"][name] for k in keeps]).numpy())
            ax.step(p, np.arange(1, len(p) + 1) / len(p), where="post", color=c, lw=2, label=f"{name} ({len(p)} tiles)")  # fmt: skip
        ax.plot([0, 1], [0, 1], color=GREY, lw=1.5, ls="--", label="uniform")
        ax.set_xlabel("posterior predictive p-value of a 16 x 16 tile", color=GREY, fontsize=9)  # fmt: skip
        ax.set_ylabel("fraction of tiles below", color=GREY, fontsize=9)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=GREY, labelsize=8)
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"Posterior predictive check: {tag}", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"ppc_{tag}.png"), dpi=140)
    plt.close(fig)
    # images: observed, one replicate, mean residual
    k = keeps[0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    vmax = float(k["image"][k["valid"]].quantile(0.995))
    vmin = float(k["image"][k["valid"]].quantile(0.01))
    for ax, x, t, kw in (
        (axes[0], k["image"], "observed", dict(cmap="gray", vmin=vmin, vmax=vmax)),
        (
            axes[1],
            k["rep"],
            "replicate from one posterior catalog",
            dict(cmap="gray", vmin=vmin, vmax=vmax),
        ),  # fmt: skip
        (
            axes[2],
            k["z_mean"],
            "mean standardised residual over catalogs",
            dict(cmap="RdBu_r", vmin=-3, vmax=3),
        ),  # fmt: skip
    ):
        x = np.ma.masked_where(~k["valid"].numpy(), x.numpy())
        im = ax.imshow(x, origin="upper", **kw)
        ax.set_title(t, fontsize=9, color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(f"{tag}: {keeps[0].get('run', '')} (masked pixels blank)", fontsize=10, color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, f"ppc_images_{tag}.png"), dpi=140)
    plt.close(fig)


def posterior(runs, num, name):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    torch.set_num_threads(4)
    results, keeps = [], []
    for run in runs:
        r, k = posterior_one(run, num)
        k["run"] = run
        results.append(r)
        keeps.append(k)
        show(run, r)
    tag = name or runs[0]
    P = pool(results) if len(results) > 1 else results[0]
    if len(results) > 1:
        show(f"{tag} (pooled over {len(runs)} runs)", P)
    figure(tag, keeps)
    with open(os.path.join(OUT, f"ppc_{tag}.json"), "w") as f:
        json.dump(dict(pooled=P, runs=results), f, indent=1)


def prior(num, seed=400):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q = torch.tensor(QS)
    out = {}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for i, reg in enumerate(rd.REGIONS):
        d = torch.load(os.path.join(rd.OUT, f"new_real_{reg}.pt"), map_location="cpu", weights_only=False)  # fmt: skip
        image, valid = d["image"], d["valid"]
        H, W = image.shape
        ok = tiles(valid).all(-1)
        real_q = tiles(image)[ok].quantile(q, dim=-1)
        sims = [rd.build_synthetic("", seed + k, shape=(H, W), save=False, slot_density=10 / 64, latent_pad=12)["image"] for k in range(num)]  # fmt: skip
        sim_q = torch.cat([tiles(x)[ok].quantile(q, dim=-1) for x in sims], dim=1)
        out[reg] = dict(tiles=int(ok.sum()))
        for k, qq in enumerate(QS):
            out[reg][str(qq)] = dict(real_median=real_q[k].median().item(), prior_median=sim_q[k].median().item(), ks=ks(real_q[k], sim_q[k]))  # fmt: skip
            ax = axes[i, k]
            for x, c, lab in ((sim_q[k], ORANGE, "simulated from the prior"), (real_q[k], INK, "real image")):  # fmt: skip
                xs = np.sort(x.numpy())
                ax.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color=c, lw=2, label=lab)  # fmt: skip
            ax.set_xscale("log")
            ax.set_title(f"{reg}: {qq} quantile of counts per 16 x 16 tile", fontsize=9, color=INK)  # fmt: skip
            ax.set_xlabel("counts", color=GREY, fontsize=9)
            ax.set_ylabel("fraction of tiles below", color=GREY, fontsize=9)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors=GREY, labelsize=8)
            ax.grid(color="#e6e6e6", lw=0.6)
            if i == 0 and k == 0:
                ax.legend(frameon=False, fontsize=8, loc="lower right")
        print(reg, json.dumps(out[reg]))
    fig.suptitle(f"Prior predictive check: development regions vs {num} images from the final prior (40 slots per tile)", fontsize=11, color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "prior_predictive.png"), dpi=140)
    with open(os.path.join(OUT, "prior_predictive.json"), "w") as f:
        json.dump(out, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["posterior", "prior"])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--num", type=int)
    ap.add_argument("--name")
    args = ap.parse_args()
    if args.what == "posterior":
        posterior(args.runs, args.num or 100, args.name)
    else:
        prior(args.num or 4)


if __name__ == "__main__":
    main()
