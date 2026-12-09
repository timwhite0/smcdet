#!/usr/bin/env python
"""Prior predictive check on the two development regions (never the target):
does an image simulated from a model and its prior look like the real one?

Usage: misspec_realism.py [--num 4] [--seed 300]

For the deployed model (params_broken) and the new one (params_r, tabulated
PSF, wings, new noise), over each real development region:

1. quantiles (0.1, 0.5, 0.9) of pixel intensity within 16x16 tiles, real
   image vs images simulated from the prior, on tiles unmasked under both
   preparations;
2. residuals of the real image about the image each model expects for the
   corrected catalog ("law" conversion), standardised by the model's noise:
   standard normal if the model were exact.

The prior's density is the average of the fit region, so tile statistics of
the dense region (denser than average) and the sparse one (sparser) are not
expected to match exactly; the residuals do not depend on the prior.

Writes results/figures/misspec_realism.png, results/misspec/realism.json.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import regions_data as rd  # noqa: E402
from common import SATURATION_MAG, load_params, make_pixel_model, render_catalog  # noqa: E402
from realism import QS, TILE, ks, tiles  # noqa: E402
from simulate import make_layout, simulate  # noqa: E402
from study import SLOT_DENSITY  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, GREY, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"


def load(name):
    return torch.load(os.path.join(rd.OUT, f"{name}.pt"), map_location="cpu", weights_only=False)  # fmt: skip


def residuals(d, params, drop):
    """Standardised residuals of a real dataset about its model's expected
    image for the corrected catalog (stars `drop` are in the fixed light)."""
    pm = make_pixel_model({**params, **d.get("params_override", {}), "psf_radius": d["psf_radius"]})  # fmt: skip
    t = d["truths"]["law"]
    locs, flux = t["locs"][~drop], t["flux"][~drop] / d["flux_to_r"]
    rate = render_catalog(pm, locs, flux, tuple(d["image"].shape)) + d["fixed_light"]
    return (d["image"] - rate) / pm.variance(rate).sqrt()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=4)
    ap.add_argument("--seed", type=int, default=300)
    args = ap.parse_args()
    old, new = load_params("params_broken"), load_params("params_r")
    model = rd.pixel_model()
    sl, _ = rd.saturated_table(model)
    q = torch.tensor(QS)
    out, panels = {}, {}
    for reg, rect in rd.REGIONS.items():
        do, dn = load(f"real_{reg}"), load(f"new_real_{reg}")
        assert torch.equal(do["image"], dn["image"])
        image = do["image"]
        H, W = image.shape
        both = do["valid"] & dn["valid"]
        ok = tiles(both).all(-1)
        real_q = tiles(image)[ok].quantile(q, dim=-1)
        layout = make_layout(old, H, W, TILE, round(SLOT_DENSITY * TILE * TILE))
        sims_o, _, _ = simulate(old, layout, args.num, args.seed, do["psf_radius"])
        sims_n = [rd.build_synthetic("", args.seed + k, shape=(H, W), save=False)["image"] for k in range(args.num)]  # fmt: skip
        qo = torch.cat([tiles(x)[ok].quantile(q, dim=-1) for x in sims_o], dim=1)
        qn = torch.cat([tiles(x)[ok].quantile(q, dim=-1) for x in sims_n], dim=1)
        # the stars each preparation carries in its fixed light
        t = do["truths"]["law"]
        drop_o = torch.from_numpy(np.nan_to_num(t["V"], nan=99.0) < SATURATION_MAG)
        fr = dn["truths"]["law"]["locs"] + np.array([rect[0], rect[2]])
        drop_n = torch.from_numpy(
            (np.abs(fr[:, None, :] - sl[None]).max(-1) < 1e-6).any(1)
        )
        zo = residuals(do, old, drop_o.numpy())[both]
        zn = residuals(dn, new, drop_n.numpy())[both]
        r = dict(
            tiles=int(ok.sum()), pixels=int(both.sum()), quantiles={}, residuals={}
        )
        for k, qq in enumerate(QS):
            r["quantiles"][str(qq)] = dict(real_median=real_q[k].median().item(), deployed_median=qo[k].median().item(), new_median=qn[k].median().item(), ks_deployed=ks(real_q[k], qo[k]), ks_new=ks(real_q[k], qn[k]))  # fmt: skip
        for name, z in (("deployed", zo), ("new", zn)):
            mad = 1.4826 * (z - z.median()).abs().median().item()
            r["residuals"][name] = dict(mean=z.mean().item(), robust_sd=mad, rms=(z**2).mean().sqrt().item(), frac_gt3=(z.abs() > 3).float().mean().item(), frac_gt5=(z.abs() > 5).float().mean().item())  # fmt: skip
        out[reg] = r
        panels[reg] = (real_q, qo, qn, zo, zn)
        print(reg, json.dumps(r, indent=1))
    os.makedirs(os.path.join(HERE, "results", "misspec"), exist_ok=True)
    with open(os.path.join(HERE, "results", "misspec", "realism.json"), "w") as f:
        json.dump(out, f, indent=1)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401

    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6))
    for i, reg in enumerate(rd.REGIONS):
        real_q, qo, qn, zo, zn = panels[reg]
        for k, qq in enumerate(QS):
            ax = axes[i, k]
            for x, c, lab, lw in ((qo[k], BLUE, "simulated, deployed model", 2), (qn[k], ORANGE, "simulated, new model", 2), (real_q[k], INK, "real image", 2)):  # fmt: skip
                xs = np.sort(x.numpy())
                ax.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color=c, lw=lw, label=lab)  # fmt: skip
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(f"{reg}: {qq} quantile of counts per tile", fontsize=9, color=INK)  # fmt: skip
            ax.set_xlabel("counts", color=GREY, fontsize=9)
            ax.set_ylabel("fraction of tiles below", color=GREY, fontsize=9)
            if i == 0 and k == 0:
                ax.legend(frameon=False, fontsize=8, loc="lower right")
        ax = axes[i, 3]
        edges = np.linspace(-8, 8, 81)
        mid = (edges[1:] + edges[:-1]) / 2
        for z, c, lab in ((zo, BLUE, "deployed model"), (zn, ORANGE, "new model")):
            h, _ = np.histogram(z.numpy().clip(-8, 8), edges, density=True)
            ax.step(mid, h.clip(1e-6), where="mid", color=c, lw=2, label=lab)
        ax.plot(mid, np.exp(-(mid**2) / 2) / np.sqrt(2 * np.pi), color=GREY, lw=1.5, ls="--", label="standard normal")  # fmt: skip
        ax.set_yscale("log")
        ax.set_ylim(1e-5, 1)
        ax.set_title(f"{reg}: real minus expected image", fontsize=9, color=INK)  # fmt: skip
        ax.set_xlabel("standardised residual (clipped at 8)", color=GREY, fontsize=9)
        ax.set_ylabel("density", color=GREY, fontsize=9)
        if i == 0:
            ax.legend(frameon=False, fontsize=8, loc="lower center")
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=GREY, labelsize=8)
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle(f"Development regions (not the target) vs {args.num} images simulated from each model and its prior; tiles and pixels unmasked under both preparations", fontsize=11, color=INK)  # fmt: skip
    fig.tight_layout()
    path = os.path.join(HERE, "results", "figures", "misspec_realism.png")
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
