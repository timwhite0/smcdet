#!/usr/bin/env python
"""Misspecification study, step 2: where is the pixel model wrong?

Uses only pixels outside the target and its gap. The catalog is turned into
SDSS fluxes with the colour law of step 1 (results/analysis/step1.json), so
that errors of the truth are not mistaken for errors of the model.

  a. Noise. The per-pixel noise measured from second differences of sky-level
     pixels, against the instrument's model and the deployed model's.
  b. Descriptions of the image, from the deployed model with the catalog
     plugged in to refits of fluxes and positions under each PSF.
  c. For each, the robust residual scatter as a function of brightness, on
     pixels far from saturated stars; fitted as
         Var = instrument + floor^2 + (c x star light)^2.
  d. PSF shape: residuals stacked around bright isolated stars (a pattern
     shared by all stars is a PSF-shape error; what is left is star-specific),
     and enclosed-flux curves against growth curves of isolated stars.
  e. Diffuse light: the background each 64-pixel block needs, against the
     star light in the block.

Writes results/analysis/step2.json and figures/misspec_step2.png.
"""

import json
import os
import sys

import numpy as np
from scipy import spatial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402

cluster.use(os.path.dirname(os.path.abspath(__file__)))  # an M71 script
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import common  # noqa: E402
from messier_shared import fit_common as mc  # noqa: E402
from messier_shared import photometry as ph  # noqa: E402
from messier_shared import regions as rg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "analysis")
RATE_EDGES = [104, 110, 118, 130, 150, 180, 230, 320, 500, 900, 2000, 5000, 60000]
FAR = 60  # px from the nearest saturated star for the "far" pixel set
GROUP_EDGES = [19, 20, 21, 22, 23, 24, 25, 26, 40]


def mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def sky_noise(F, usable):
    """Robust sd of second differences of sky-level pixels, in units of the
    instrument's prediction. For white noise with pixel variance v,
    x[i-1] - 2 x[i] + x[i+1] has variance v[i-1] + 4 v[i] + v[i+1], and smooth
    structure (the PSF is ~3 pixels wide) largely cancels."""
    x, g, dv = F["counts"], F["gain"], F["dark_variance"]
    out = {}
    for axis, name in ((0, "rows"), (1, "cols")):
        a = np.moveaxis(x, axis, 0)
        ok = np.moveaxis(usable, axis, 0)
        d = a[:-2] - 2 * a[1:-1] + a[2:]
        v = (a[:-2].clip(1) + 4 * a[1:-1].clip(1) + a[2:].clip(1)) / g + 6 * dv
        m = ok[:-2] & ok[1:-1] & ok[2:] & (a[1:-1] < 110)
        out[name] = dict(n=int(m.sum()), ratio=float(mad(d[m] / np.sqrt(v[m]))))
    return out


def noise_curve(d, rate, sky, far, gain, dark, mult):
    rows = []
    for a, b in zip(RATE_EDGES[:-1], RATE_EDGES[1:]):
        s = far & (rate >= a) & (rate < b)
        if s.sum() < 60:
            continue
        mr = float(np.median(rate[s]))
        rows.append(dict(
            rate=mr, n=int(s.sum()), star_light=mr - float(np.median(sky[s])),
            robust_sd=float(mad(d[s])), inst_sd=float(np.sqrt(mr / gain + dark)),
            model_sd=float(np.sqrt(mult * mr)),
        ))  # fmt: skip
    X = np.array([r["star_light"] for r in rows])
    Y = np.array([r["robust_sd"] ** 2 - r["inst_sd"] ** 2 for r in rows])
    W = np.array([r["n"] for r in rows])
    A = np.column_stack([np.ones(len(X)), X**2])
    wt = np.sqrt(W) / np.maximum(np.abs(Y), 1.0)  # relative errors
    co = np.linalg.lstsq(A * wt[:, None], Y * wt, rcond=None)[0]
    return rows, float(np.sqrt(max(co[0], 0))), float(np.sqrt(max(co[1], 0)))


def main():
    with open(os.path.join(OUT, "step1.json")) as f:
        law = json.load(f)["colour_law"]
    S = mc.load()
    F, cat = S["F"], S["cat"]
    g, dv = F["gain"], F["dark_variance"]
    n = len(cat["V"])
    V, VI, locs = cat["V"], cat["VI"], cat["locs"]
    valid = (V < 99) & (cat["I"] < 99)
    params = common.load_params("params")
    mult = params["noise_multiplicative"]
    rep = dict(gain=g, dark_variance=dv, deployed_noise_multiplier=mult)

    # ---- a. noise
    bad = S["sat"] | S["bad"] | rg.forbidden()
    rep["sky_noise"] = sky_noise(F, ~bad)
    sky_level = float(np.median(F["sky"][S["pix"]]))
    rep["sky_sd"] = dict(instrument=float(np.sqrt(sky_level / g + dv)), deployed=float(np.sqrt(mult * params["background"])))  # fmt: skip
    print(f"(a) noise of sky-level pixels / instrument model: {rep['sky_noise']['rows']['ratio']:.3f} along rows, {rep['sky_noise']['cols']['ratio']:.3f} along columns; instrument sd at sky {rep['sky_sd']['instrument']:.2f} counts, deployed model {rep['sky_sd']['deployed']:.2f}")  # fmt: skip

    # ---- b. descriptions of the image
    fV = np.where(valid, 10 ** ((22.5 - np.minimum(V, 40)) / 2.5), 0.0)
    r_mag = np.minimum(V, 40) + law["intercept"] + law["slope"] * VI
    f_r = np.where(valid, 10 ** ((22.5 - r_mag) / 2.5), 0.0)
    T = mc.star_table(S, f_r)
    N = len(T["V"])
    pr, pc = np.nonzero(S["pix"])
    pix_index = np.full(S["pix"].shape, -1)
    pix_index[pr, pc] = np.arange(len(pr))
    y = F["counts"][pr, pc]
    sky = F["sky"][pr, pc]
    models = {}
    # the deployed model with the catalog plugged in: V < 24 only, V fluxes at
    # 241.008 counts per nmgy, analytic PSF (radius 16; 32 for saturated stars)
    ap16, ap32 = ph.AnalyticPsf(params, 16), ph.AnalyticPsf(params, 32)
    one = np.ones(F["calib"].shape)
    inm = np.concatenate([valid & (V < 24), np.zeros(N - n, bool)])
    reg, satm = inm & ~T["saturated"], inm & T["saturated"]
    fVN = np.concatenate([fV, np.zeros(N - n)])
    light = ph.design(ap16, T["locs"][reg], pix_index, one) @ fVN[reg]
    light += ph.design(ap32, T["locs"][satm], pix_index, one) @ fVN[satm]
    models["deployed model, catalog plugged in"] = dict(rate=params["background"] + params["adu_per_nmgy"] * light)  # fmt: skip
    tied = np.full(N, -1)
    k = 0
    for a, b in zip(GROUP_EDGES[:-1], GROUP_EDGES[1:]):
        s = valid & (V >= a) & (V < b) & ~T["saturated"][:n]
        med = np.median(VI[s])
        for side in (0, 1):
            tied[:n][s & ((VI < med) if side == 0 else (VI >= med))] = k
            k += 1
    free = (np.nan_to_num(T["V"], nan=0) < 19) | T["saturated"]
    shift = (np.nan_to_num(T["V"], nan=99) < 19) & ~T["saturated"]
    kl = ph.KLPsfRenderer()
    for name, psf, sh in (
        ("fluxes refitted, deployed PSF", ap16, None),
        ("fluxes refitted, SDSS PSF", kl, None),
        ("fluxes and positions refitted, deployed PSF", ap16, shift),
        ("fluxes and positions refitted, SDSS PSF", kl, shift),
    ):
        o = mc.fit(S, T, psf, free, shift=sh, bg="block", tied=tied)
        assert np.array_equal(o["pix"][0], pr)
        models[name] = dict(rate=o["rate"], flux=o["flux"], background=o["background"])

    # ---- c. residual scatter against brightness, far from saturated stars
    sl = T["locs"][T["saturated"]]
    tree = spatial.cKDTree(sl)
    dsat = tree.query(np.column_stack([pr + 0.5, pc + 0.5]))[0]
    far = dsat >= FAR
    rep["far_pixels"] = int(far.sum())
    rep["models"] = {}
    for name, m in models.items():
        d = y - m["rate"]
        rows, floor, prop = noise_curve(d, m["rate"], sky, far, g, dv, mult)
        zm = d[far] / np.sqrt(mult * m["rate"][far].clip(1))
        zi = d[far] / np.sqrt(m["rate"][far].clip(1) / g + dv)
        rep["models"][name] = dict(
            curve=rows, floor_sd=floor, proportional=prop,
            z_model_robust_sd=float(mad(zm)), z_model_rms=float(np.sqrt((zm**2).mean())),
            z_model_frac_over_3=float((np.abs(zm) > 3).mean()),
            z_inst_robust_sd=float(mad(zi)),
        )  # fmt: skip
        print(f"(c) {name}: excess sd = sqrt({floor:.2f}^2 + ({prop:.4f} x star light)^2); far pixels: z under the deployed noise model: robust sd {mad(zm):.3f}, rms {np.sqrt((zm**2).mean()):.2f}, |z|>3: {(np.abs(zm) > 3).mean():.4f}; under instrument noise: robust sd {mad(zi):.2f}")  # fmt: skip
        print("      rate:        " + " ".join(f"{r['rate']:7.0f}" for r in rows))
        print("      measured sd: " + " ".join(f"{r['robust_sd']:7.1f}" for r in rows))
        print("      instrument:  " + " ".join(f"{r['inst_sd']:7.1f}" for r in rows))
        print("      deployed:    " + " ".join(f"{r['model_sd']:7.1f}" for r in rows))

    # ---- d. PSF shape
    R, C = F["counts"].shape
    ctree = spatial.cKDTree(locs)
    dstar = tree.query(locs)[0]
    cand = np.nonzero(valid & (V >= 14.5) & (V < 18.0) & ~T["saturated"][:n] & (dstar > 30))[0]  # fmt: skip
    sel = []
    for kk in cand:
        nb = [j for j in ctree.query_ball_point(locs[kk], 5.0) if j != kk]
        if fV[nb].sum() < 0.3 * fV[kk] and (not nb or np.hypot(*(locs[nb] - locs[kk]).T).min() > 2.5):  # fmt: skip
            sel.append(kk)
    sel = np.array(sel)
    Hh = 7
    yy, xx = np.mgrid[-Hh : Hh + 1, -Hh : Hh + 1]
    core = np.hypot(yy, xx) <= 3
    rep["stacks"] = {}
    stacks = {}
    for name in ("fluxes and positions refitted, deployed PSF", "fluxes and positions refitted, SDSS PSF"):  # fmt: skip
        m = models[name]
        D = np.full((R, C), np.nan)
        D[pr, pc] = y - m["rate"]
        P, keep = [], []
        for kk in sel:
            i, j = int(np.floor(locs[kk, 0])), int(np.floor(locs[kk, 1]))
            patch = D[i - Hh : i + Hh + 1, j - Hh : j + Hh + 1]
            if patch.shape == (2 * Hh + 1, 2 * Hh + 1) and np.isfinite(patch).all() and m["flux"][kk] > 0:  # fmt: skip
                P.append(patch / (m["flux"][kk] / F["calib"][j]))
                keep.append(kk)
        P, keep = np.array(P), np.array(keep)
        pat = np.median(P, 0)
        fb = S["fit_block"][np.floor(locs[keep, 0]).astype(int), np.floor(locs[keep, 1]).astype(int)]  # fmt: skip
        corr = float(np.corrcoef(np.median(P[fb], 0)[core], np.median(P[~fb], 0)[core])[0, 1])  # fmt: skip
        peak = float(kl.kl.at(1000, 1800).max())
        noise = float(np.median([np.sqrt(0.06 * c / g) / c for c in m["flux"][keep] / F["calib"][1800]]))  # fmt: skip
        rep["stacks"][name] = dict(
            n=int(len(P)), pattern_rms_over_peak=float(np.sqrt((pat[core] ** 2).mean()) / peak),
            pattern_max_over_peak=float(np.abs(pat[core]).max() / peak),
            star_sd_over_peak=float(np.median(1.4826 * np.median(np.abs(P - pat), 0)[core]) / peak),
            instrument_noise_over_peak=noise / peak, split_half_correlation=corr,
        )  # fmt: skip
        stacks[name] = pat
        st = rep["stacks"][name]
        print(f"(d) {name}: {st['n']} stars; shared residual pattern rms {100 * st['pattern_rms_over_peak']:.1f}% of the PSF peak (max {100 * st['pattern_max_over_peak']:.1f}%), reproduced between halves of the field with correlation {corr:.2f}; star-to-star sd {100 * st['star_sd_over_peak']:.1f}% of the peak (instrument noise alone: {100 * st['instrument_noise_over_peak']:.1f}%)")  # fmt: skip
    a0 = kl.kl.at(1000, 1800)
    r0 = np.hypot(*(np.mgrid[0:51, 0:51] - 25))
    a1 = ph.AnalyticPsf(params, 25).render_many(np.array([[1000.5, 1800.5]]))[0][0]
    radii = [2, 3, 4, 6, 8, 10, 12]
    # growth curves of the cleanest stars: light within a radius / fitted flux
    m = models["fluxes and positions refitted, SDSS PSF"]
    D = np.full((R, C), np.nan)
    D[pr, pc] = y - m["rate"]
    own_psf = ph.design(kl, locs[sel], pix_index, F["calib"])
    grow = []
    for q, kk in enumerate(sel):
        nb = [j for j in ctree.query_ball_point(locs[kk], 8.0) if j != kk]
        if fV[nb].sum() > 0.05 * fV[kk] or m["flux"][kk] <= 0:
            continue
        img = D.copy()
        col = own_psf[:, q].toarray().ravel() * m["flux"][kk]
        img[pr, pc] += col
        i, j = int(locs[kk, 0]), int(locs[kk, 1])
        Y, X = np.mgrid[i - 13 : i + 14, j - 13 : j + 14]
        dist = np.hypot(Y + 0.5 - locs[kk, 0], X + 0.5 - locs[kk, 1])
        patch = img[i - 13 : i + 14, j - 13 : j + 14]
        if patch.shape != dist.shape or not np.isfinite(patch[dist <= 12]).all():
            continue
        grow.append([patch[dist <= r].sum() * F["calib"][j] / m["flux"][kk] for r in radii])  # fmt: skip
    grow = np.array(grow)
    rep["enclosed_flux"] = dict(
        radii=radii, measured=np.median(grow, 0).tolist(), n_stars=int(len(grow)),
        sdss_psf=[float(a0[r0 <= r].sum()) for r in radii],
        deployed_psf=[float(a1[r0 <= r].sum()) for r in radii],
    )  # fmt: skip
    E = rep["enclosed_flux"]
    print(f"(d) enclosed flux within {radii} px: measured on {E['n_stars']} isolated stars {np.round(E['measured'], 3).tolist()}; SDSS PSF {np.round(E['sdss_psf'], 3).tolist()}; deployed PSF {np.round(E['deployed_psf'], 3).tolist()}")  # fmt: skip

    # ---- e. diffuse light
    m = models["fluxes refitted, SDSS PSF"]
    blk = S["block"][pr, pc]
    ub, inv = np.unique(blk, return_inverse=True)
    npx = np.bincount(inv)
    use = npx > 800
    bgb = np.array([np.median(m["background"][inv == q]) for q in range(len(ub))])
    star = m["rate"] - sky - m["background"]
    slb = np.array([np.mean(star[inv == q]) for q in range(len(ub))])
    A = np.column_stack([np.ones(use.sum()), slb[use]])
    w = np.sqrt(npx[use])
    co = np.linalg.lstsq(A * w[:, None], bgb[use] * w, rcond=None)[0]
    rng = np.random.default_rng(0)
    bs = np.array([np.linalg.lstsq((A * w[:, None])[ii], (bgb[use] * w)[ii], rcond=None)[0] for ii in rng.integers(0, use.sum(), (1000, use.sum()))])  # fmt: skip
    rep["diffuse"] = dict(
        blocks=int(use.sum()), background=bgb[use].tolist(), star_light=slb[use].tolist(),
        intercept=float(co[0]), intercept_se=float(bs[:, 0].std()),
        slope=float(co[1]), slope_se=float(bs[:, 1].std()),
        correlation=float(np.corrcoef(slb[use], bgb[use])[0, 1]),
        range=[float(bgb[use].min()), float(bgb[use].max())],
    )  # fmt: skip
    Df = rep["diffuse"]
    print(f"(e) background needed per 64-px block (counts above the SDSS sky): {Df['range'][0]:.1f} to {Df['range'][1]:.1f}; = {Df['intercept']:+.1f} ({Df['intercept_se']:.1f}) + {Df['slope']:.4f} ({Df['slope_se']:.4f}) x mean star light in the block; correlation {Df['correlation']:.2f} over {Df['blocks']} blocks")  # fmt: skip

    with open(os.path.join(OUT, "step2.json"), "w") as f:
        json.dump(rep, f, indent=1)
    figure(rep, stacks, kl.kl.at(1000, 1800).max())


def figure(rep, stacks, peak):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, blue, orange, grey = "#33373d", "#2f6fb0", "#c8642a", "#9aa0a8"
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))
    a = ax[0]
    for name, col, mk in (("deployed model, catalog plugged in", grey, "s"), ("fluxes and positions refitted, deployed PSF", orange, "^"), ("fluxes and positions refitted, SDSS PSF", blue, "o")):  # fmt: skip
        c = rep["models"][name]["curve"]
        a.loglog([r["rate"] for r in c], [r["robust_sd"] for r in c], color=col, marker=mk, ms=4, lw=1.3, label="measured: " + name)  # fmt: skip
    c = rep["models"]["fluxes and positions refitted, SDSS PSF"]["curve"]
    a.loglog([r["rate"] for r in c], [r["inst_sd"] for r in c], color=ink, ls=":", lw=1.5, label="instrument noise")  # fmt: skip
    a.loglog([r["rate"] for r in c], [r["model_sd"] for r in c], color=ink, ls="--", lw=1.5, label="deployed model's noise")  # fmt: skip
    a.set_xlabel("model rate (counts)")
    a.set_ylabel("robust sd of the residual (counts)")
    a.set_title("the model's noise is too large for faint pixels,\ntoo small for bright ones", fontsize=10)  # fmt: skip
    a.legend(fontsize=6.5, frameon=False)
    for a, name in zip(ax[1:3], stacks):
        pat = stacks[name] / peak * 100
        v = 5
        im = a.imshow(pat[2:-2, 2:-2], cmap="RdBu_r", vmin=-v, vmax=v, extent=(-5.5, 5.5, 5.5, -5.5))  # fmt: skip
        st = rep["stacks"][name]
        a.set_title(f"{name.split(', ')[1]}: shared residual, % of PSF peak\n(rms {100 * st['pattern_rms_over_peak']:.1f}%, {st['n']} stars, halves agree r = {st['split_half_correlation']:.2f})", fontsize=9)  # fmt: skip
        a.set_xlabel("column offset (px)")
        a.set_ylabel("row offset (px)")
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
    a = ax[3]
    Df = rep["diffuse"]
    a.scatter(Df["star_light"], Df["background"], s=22, color=blue)
    x = np.array([0, max(Df["star_light"])])
    a.plot(x, Df["intercept"] + Df["slope"] * x, color=ink, lw=1.3, label=f"{Df['intercept']:+.1f} + {Df['slope']:.3f} x star light")  # fmt: skip
    a.axhline(0, color=grey, ls="--", lw=1, label="deployed model (SDSS sky only)")
    a.set_xlabel("mean star light in the block (counts per pixel)")
    a.set_ylabel("background needed above the SDSS sky (counts)")
    a.set_title("diffuse light the model lacks, per 64-px block", fontsize=10)
    a.legend(fontsize=7, frameon=False)
    for a in (ax[0], ax[3]):
        a.tick_params(labelsize=8, colors=ink)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.suptitle("Step 2: where the pixel model is wrong (pixels outside the target only)", fontsize=11, color=ink)  # fmt: skip
    fig.tight_layout()
    path = os.path.join(HERE, "results", "figures", "misspec_step2.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
