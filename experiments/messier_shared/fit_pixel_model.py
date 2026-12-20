#!/usr/bin/env python
"""The pixel model of a cluster, fitted on all pixels outside the target, and
the truth conversion under it.

    fit_pixel_model.py [--guess-law FILE]     (from the cluster's folder,
                                               after fit_first_pass.py)

The model was chosen for M71 by held-out pixel log-likelihood
(experiments/m71/misspec_stepB.py): an empirical PSF
(cubic B-spline core, radial wings) and Gaussian noise with variance
rate / gain + dark + (c x star light)^2. A cluster whose field.py sets
PSF_ROW gets a PSF whose core depends on the star's frame row
(pixfit.RowCore), fitted after the single PSF and used in everything that
follows: the noise, the fluxes and the conversion.

Flux convention: a star's flux is its light within the (2 x 16 + 1)^2 pixels
around it (the sampler's PSF patch sums to one); light farther out is "wing"
light. The conversion from the catalog's V to this flux is re-measured here,
since the convention differs from the pipeline PSF's used in the first pass.

Writes data/pixel_model.pkl, data/colour_law.json, results/analysis/final.json.
"""

import argparse
import json
import os
import pickle
import sys

import numpy as np
from scipy import ndimage, spatial

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared import fit_common as mc  # noqa: E402
from messier_shared import photometry as ph  # noqa: E402
from messier_shared import pixfit as pf  # noqa: E402
from messier_shared import regions as rg  # noqa: E402
from messier_shared.fit_common import block_bootstrap, mad, robust_poly  # noqa: E402

HERE = cluster.root()  # the cluster's folder (run from it, or set SMCDET_CLUSTER)
OUT = os.path.join(HERE, "results", "analysis")
RADIUS = 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guess-law", help="JSON file of the conversion used for the first guesses of the fluxes (default: the first pass's, data/colour_law_step1.json)")  # fmt: skip
    ap.add_argument("--fixed-slope", type=float, help="hold the conversion's slope at this value and fit only its intercept (for a field with too few isolated stars to measure the slope)")  # fmt: skip
    args = ap.parse_args()
    with open(args.guess_law or cluster.data("colour_law_step1.json")) as fh:
        guess = json.load(fh)
    S, T, tied, free, shift = mc.setup(guess)
    F = S["F"]
    g, dv = F["gain"], F["dark_variance"]
    n = len(S["cat"]["V"])
    V, VI = S["cat"]["V"], S["cat"]["VI"]
    rep = {}
    mc.log("empirical PSF on all pixels outside the target")
    core0 = pf.SplineCore.from_image(ph.KLPsfRenderer().kl.at(*mc.psf_start()), 9)
    # saturated stars: wing fluxes held at the catalog's (checked below)
    core, w, locs = pf.fit_empirical(S, T, core0, S["pix"], free, tied, shift, rounds=5, log=mc.log, fit_sat=False)  # fmt: skip
    single = core  # the PSF's table and its normalisation are this core's
    row = mc.psf_row()
    if row is not None:
        # the core's shape as a function of the star's frame row
        mc.log(f"row dependence of the PSF: three shape terms, polynomials of degree {row['degree']} in the row over {row['range'][:2]}")  # fmt: skip
        core, locs, row_se = pf.fit_row_terms(S, T, single, w, S["pix"], free, tied, shift, locs, row["range"], row["degree"], log=mc.log)  # fmt: skip
        at = np.linspace(row["range"][0], row["range"][1], 5)
        peaks = [float(pf.psf_patch(core.at(r), w, 4).max()) for r in at]
        sums = [float(pf.psf_patch(core.at(r), w, RADIUS).sum()) for r in at]
        rep["psf_row"] = dict(theta=core.theta.tolist(), se=row_se.tolist(), range=list(row["range"]), degree=row["degree"], rows=at.tolist(),
                              amplitudes=core.amplitudes(at).tolist(), peak=peaks, patch_sum=sums)  # fmt: skip
        mc.log("   at rows " + " ".join(f"{r:.0f}" for r in at) + ": peak " + " ".join(f"{p:.4f}" for p in peaks) + "; patch sum " + " ".join(f"{v:.5f}" for v in sums))  # fmt: skip

    # noise: held-out residuals (pixel parities) over all blocks
    Tm = dict(T, locs=locs)
    hv = mc.heldout(S, Tm, tied, free, None, core, w, None, np.ones_like(S["pix"]), fit_sat=False)  # fmt: skip
    noise = pf.fit_noise(hv["d"], hv["rate"], hv["star"], g, dv, "prop")
    z = hv["d"] / np.sqrt(pf.variance(hv["rate"], hv["star"], g, dv, 0.0, noise["c"]))
    rep["noise"] = dict(c=noise["c"], z_robust_sd=float(mad(z)), z_sd=float(z.std()), over3=float((np.abs(z) > 3).mean()), over5=float((np.abs(z) > 5).mean()))  # fmt: skip
    mc.log(f"noise: c = {noise['c']:.4f}; held-out standardised residuals: robust sd {mad(z):.3f}, sd {z.std():.3f}, |z|>3 {np.mean(np.abs(z) > 3):.4f}, |z|>5 {np.mean(np.abs(z) > 5):.5f}")  # fmt: skip

    # final fit: fluxes for the conversion, background, per-block check
    nz = (0.0, noise["c"])
    o = pf.fit_fluxes(S, Tm, core, w, S["pix"], free, tied, noise=nz, fit_sat=False)
    ob = pf.fit_fluxes(S, Tm, core, w, S["pix"], free, tied, noise=nz, bg_blocks=S["block"], fit_sat=False)  # fmt: skip
    of = pf.fit_fluxes(
        S, Tm, core, w, S["pix"], free, tied, noise=nz
    )  # saturated fluxes freed
    pr, pc = o["pix"]
    ub, inv = np.unique(S["block"][pr, pc], return_inverse=True)
    npx = np.bincount(inv)
    use = npx > 800
    bgb = ob["block_bg"][use]
    star_b = np.array([ob["star"][inv == q].mean() for q in range(len(ub))])[use]
    slope = np.polyfit(star_b, bgb, 1, w=np.sqrt(npx[use]))
    rep["background"] = dict(offset=float(o["block_bg"][0]), block_sd=float(np.sqrt(np.average((bgb - np.average(bgb, weights=npx[use])) ** 2, weights=npx[use]))),
                             block_range=[float(bgb.min()), float(bgb.max())], slope_on_star_light=float(slope[0]), blocks=int(use.sum()))  # fmt: skip
    mc.log(f"background: {o['block_bg'][0]:+.2f} counts relative to the pipeline's sky; per 64-px block: sd {rep['background']['block_sd']:.2f}, range {bgb.min():+.1f}..{bgb.max():+.1f}, slope on star light {slope[0]:+.4f} ({use.sum()} blocks)")  # fmt: skip

    # saturated stars: wing flux against the catalog's (their cores are masked)
    si = np.nonzero(T["saturated"])[0]
    sat = []
    ring = (
        rg.sat_mask()
    )  # the ring of pixels a saturated star is checked on starts at the mask
    for q in si:
        dq = np.hypot(pr + 0.5 - locs[q, 0], pc + 0.5 - locs[q, 1])
        sat.append(dict(loc=T["locs"][q].tolist(), catalog=float(T["guess"][q]), fitted=float(of["flux"][q]), npix=int(((dq >= ring) & (dq < ring + 20)).sum())))  # fmt: skip
    ratio = np.array([e["fitted"] / e["catalog"] for e in sat if e["catalog"] > 0 and e["npix"] > 600])  # fmt: skip
    if len(ratio) == 0:  # no saturated star seen through enough pixels (NGC 5466)
        rep["saturated"] = dict(stars=sat, n=0, ratio_median=None, ratio_quartiles=None, log_sd=0.0)  # fmt: skip
        mc.log(f"no saturated star is seen through >= 600 pixels at {ring}-{ring + 20} px; their wing fluxes stay at {pf.SAT_DEFAULT} x the catalog's")  # fmt: skip
    else:
        rep["saturated"] = dict(stars=sat, n=int(len(ratio)), ratio_median=float(np.median(ratio)), ratio_quartiles=np.percentile(ratio, [25, 75]).tolist(), log_sd=float(np.std(np.log(ratio[ratio > 0]))))  # fmt: skip
    if len(ratio):
        mc.log(f"saturated stars seen through >= 600 pixels at {ring}-{ring + 20} px: n = {len(ratio)}; wing flux / catalog flux when freed: median {np.median(ratio):.3f}, quartiles {np.percentile(ratio, 25):.2f}-{np.percentile(ratio, 75):.2f} (held at {pf.SAT_DEFAULT} in the fit)")  # fmt: skip

    # the conversion V -> r under this PSF (same selection as step 1)
    flux, cat_locs = o["flux"][:n], S["cat"]["locs"]
    se = mc.flux_se(o)[:n]
    cover = np.asarray(o["A"].multiply(F["calib"][pc][:, None]).sum(0)).ravel()[:n]
    valid = (V < 99) & (S["cat"]["I"] < 99)
    fV = np.where(valid, 10 ** ((22.5 - np.minimum(V, 40)) / 2.5), 0.0)
    # every catalog star's measurement under this PSF (to study the selection)
    with open(os.path.join(OUT, "star_fluxes.pkl"), "wb") as f:
        pickle.dump(dict(flux=flux, se=se, cover=cover, free=o["free"][:n], saturated=T["saturated"][:n], V=V, VI=S["cat"]["VI"], valid=valid, locs=cat_locs, block=S["block"]), f)  # fmt: skip
    tree = spatial.cKDTree(cat_locs)
    base = np.nonzero(valid & (V >= 14.5) & (V < 21) & ~T["saturated"][:n] & (cover > 0.9) & o["free"][:n] & (flux > 0))[0]  # fmt: skip
    keep = []
    for k in base:
        nb = [j for j in tree.query_ball_point(cat_locs[k], 5.0) if j != k]
        if fV[nb].sum() < 0.3 * fV[k] and (not nb or np.hypot(*(cat_locs[nb] - cat_locs[k]).T).min() > 1.5):  # fmt: skip
            keep.append(k)
    sel = np.array(keep)
    semag = 1.0857 * se[sel] / flux[sel]
    sel, semag = sel[semag < 0.05], semag[semag < 0.05]
    dm, col = 22.5 - 2.5 * np.log10(flux[sel]) - V[sel], VI[sel]
    blk = S["block"][np.floor(cat_locs[sel, 0]).astype(int), np.floor(cat_locs[sel, 1]).astype(int)]  # fmt: skip
    if args.fixed_slope is None:
        c, s, _ = robust_poly(col, dm, 1)
        bs = block_bootstrap(blk, lambda idx: robust_poly(col[idx], dm[idx], 1)[0])
    else:  # intercept only
        b = args.fixed_slope
        c = np.array([b, robust_poly(col, dm - b * col, 0)[0][0]])
        bi = block_bootstrap(blk, lambda idx: robust_poly(col[idx], dm[idx] - b * col[idx], 0)[0])  # fmt: skip
        bs = np.column_stack([np.full(len(bi), b), bi[:, 0]])
    res = dm - np.polyval(c, col)
    br = V[sel] < 19
    intrinsic = float(np.sqrt(max(mad(res[br]) ** 2 - np.median(semag[br] ** 2), 0.0)))
    with open(os.path.join(HERE, "data", "colour_law_step1.json")) as f:
        old = json.load(f)
    law = dict(intercept=float(c[1]), slope=float(c[0]), cap=1.7, intrinsic_sd=intrinsic, colour_range=[float(col.min()), float(col.max())],
               psf="empirical PSF, unit sum over the 33 x 33 pixels around the star", n=int(len(sel)),
               step1_at_1=float(old["intercept"] + old["slope"]),
               intercept_se=float(bs[:, 1].std()), slope_se=float(bs[:, 0].std()), at_1=float(np.polyval(c, 1.0)), at_1_se=float(np.polyval(bs.T, 1.0).std()))  # fmt: skip
    if args.fixed_slope is not None:
        law["slope_fixed"] = True
    rep["colour_law"] = law
    # the stars of the conversion fit (for paper_figures.py conversion)
    with open(os.path.join(OUT, "colour_law_stars.pkl"), "wb") as f:
        pickle.dump(dict(dm=dm, col=col, V=V[sel], semag=semag, blk=blk, locs=cat_locs[sel], coef=np.asarray(c), res=res), f)  # fmt: skip
    rep["colour_law_step1"] = old
    mc.log(f"r - V = {law['intercept']:.4f} ({law['intercept_se']:.4f}) + {law['slope']:.4f} ({law['slope_se']:.4f}) (V - I), n = {law['n']}; at V - I = 1: {law['at_1']:+.4f} ({law['at_1_se']:.4f}); scatter of bright stars {mad(res[br]):.4f}, conversion scatter <= {intrinsic:.4f} mag. Under the pipeline PSF (step 1): {old['intercept']:.4f} + {old['slope']:.4f} (V - I)")  # fmt: skip
    with open(os.path.join(HERE, "data", "colour_law.json"), "w") as f:
        json.dump(law, f, indent=1)

    # the PSF as one spline over the patch, and the wing beyond it
    # (for a PSF that depends on the row this is the part that does not; the
    # row terms are tables of their own, pixfit.row_tables)
    patch = pf.psf_patch(single, w, RADIUS + 4)
    table = ndimage.spline_filter(patch, order=3, mode="mirror")
    whole = pf.SplineCore(table)
    chk = max(np.abs(pf.psf_patch(whole, None, RADIUS, p) - pf.psf_patch(single, w, RADIUS, p)).max() for p in ((0.5, 0.5), (0.2, 0.9), (0.99, 0.01)))  # fmt: skip
    encl = {r: float(patch[np.hypot(*(np.mgrid[-RADIUS - 4 : RADIUS + 5, -RADIUS - 4 : RADIUS + 5])) <= r].sum()) for r in (2, 3, 4, 6, 8, 12, 16)}  # fmt: skip
    rr = np.arange(0, 170.0)
    far = float((2 * np.pi * rr * pf.wing_value(w, rr))[rr > RADIUS].sum())
    rep["psf"] = dict(peak=float(patch.max()), patch_sum=float(pf.psf_patch(single, w, RADIUS).sum()), enclosed=encl, light_beyond_16=far, single_spline_error=float(chk / patch.max()))  # fmt: skip
    mc.log(f"PSF: peak {patch.max():.4f}; enclosed flux {encl}; light beyond 16 px: {100 * far:.1f}% of the flux; one spline for core + wing reproduces it to {100 * chk / patch.max():.3f}% of the peak")  # fmt: skip
    model = dict(
        psf_table=table, psf_radius=RADIUS, core_coef=single.coef, wing_knots=pf.KNOTS, wing=w,
        psf_row=None if row is None else dict(theta=core.theta, range=tuple(row["range"]), degree=row["degree"]),
        gain=g, dark_variance=dv, noise_c=noise["c"], counts_per_nmgy=float(1 / np.median(F["calib"])),
        background_offset=float(o["block_bg"][0]), astrometry=json.load(open(os.path.join(OUT, "step1.json")))["astrometry"],
        sat_default=pf.SAT_DEFAULT, sat_log_sd=rep["saturated"]["log_sd"], colour_law=law,
    )  # fmt: skip
    with open(os.path.join(HERE, "data", "pixel_model.pkl"), "wb") as f:
        pickle.dump(model, f)
    with open(os.path.join(OUT, "final.json"), "w") as f:
        json.dump(rep, f, indent=1)
    mc.log("done")


if __name__ == "__main__":
    main()
