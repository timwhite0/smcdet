#!/usr/bin/env python
"""Misspecification study, step 1: is the Hubble-derived "truth" right?

Uses only pixels outside the target and its gap (regions.py). Forced
photometry with the SDSS pipeline's PSF at the catalog positions gives each
star's flux in the frame's own calibration, to compare with the catalog.

  a. Photometry. The catalog magnitude the project has used as "r" is Johnson
     V (Vega). Fit r_SDSS - V = a + b (V - I) on well-measured stars in "fit"
     blocks, check it on "validate" blocks, and bootstrap blocks for errors.
     For stars too faint to measure singly, estimate one flux ratio per
     magnitude x colour group (tied fit) and compare with the law.
  b. Astrometry. Position offsets of bright stars (first-order shift terms).
  c. What the photometric mismatch does to counts per magnitude bin.
  d. Catalog completeness: bright light with no catalog star, and bright
     catalog stars with no light.

Writes results/analysis/step1.json, step1.pkl and figures/misspec_step1.png.
"""

import json
import os
import pickle
import sys

import numpy as np
from scipy import ndimage, spatial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402

cluster.use(os.path.dirname(os.path.abspath(__file__)))  # an M71 script
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import misspec_common as mc  # noqa: E402
from messier_shared import photometry as ph  # noqa: E402
from messier_shared import regions as rg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "analysis")
MAG_EDGES = [14, 17, 19, 20, 21, 22, 23, 24]
GROUP_EDGES = [19, 20, 21, 22, 23, 24, 25, 26, 40]


def mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def robust_poly(x, y, deg, iters=20):
    """Polynomial fit with iterated 3-sigma (robust sd) clipping."""
    keep = np.ones(len(x), bool)
    for _ in range(iters):
        c = np.polyfit(x[keep], y[keep], deg)
        r = y - np.polyval(c, x)
        keep = np.abs(r) < 3 * mad(r[keep])
    return c, mad(r[keep]), keep


def block_of(S, locs):
    i = np.floor(locs[:, 0]).clip(0, S["block"].shape[0] - 1).astype(int)
    j = np.floor(locs[:, 1]).clip(0, S["block"].shape[1] - 1).astype(int)
    return S["block"][i, j], S["fit_block"][i, j]


def block_bootstrap(blk, stat, reps=500, seed=0):
    rng = np.random.default_rng(seed)
    ub = np.unique(blk)
    groups = {b: np.nonzero(blk == b)[0] for b in ub}
    out = []
    for _ in range(reps):
        idx = np.concatenate([groups[b] for b in rng.choice(ub, len(ub))])
        out.append(stat(idx))
    return np.array(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    S = mc.load(uncatalogued=False)  # this script finds them
    cat = S["cat"]
    n = len(cat["V"])
    V, VI, locs = cat["V"], cat["VI"], cat["locs"]
    valid = (V < 99) & (cat["I"] < 99)
    report = dict(
        analysis_pixels=int(S["pix"].sum()),
        extra_saturated=S["extra"].round(1).tolist(),
        catalog_stars=n,
    )
    print(f"analysis pixels: {report['analysis_pixels']}; saturated stars absent from the catalog: {report['extra_saturated']}")  # fmt: skip

    # ---- pass 1: every star with V < 23 free, shifts for bright stars
    fV = np.where(valid, 10 ** ((22.5 - np.minimum(V, 40)) / 2.5), 0.0)
    T = mc.star_table(S, fV * mc.OLD_SCALE)
    psf = ph.KLPsfRenderer()
    free = np.nan_to_num(T["V"], nan=0) < 23
    shift_sel = (T["V"] >= 14.5) & (T["V"] < 19) & ~T["saturated"]
    o = mc.fit(S, T, psf, free, shift=shift_sel)
    se = mc.flux_se(o)
    flux, fse = o["flux"][:n], se[:n]
    cover = np.asarray(o["A"].multiply(S["F"]["calib"][o["pix"][1]][:, None]).sum(0)).ravel()[:n]  # fmt: skip
    blk, fitb = block_of(S, locs)

    # isolation measures from the catalog
    tree = spatial.cKDTree(locs)
    base = np.nonzero(valid & (V >= 14.5) & (V < 22.5) & ~T["saturated"][:n] & (cover > 0.9) & o["free"][:n] & (flux > 0))[0]  # fmt: skip
    contam = np.full(n, np.inf)
    nearest = np.full(n, np.inf)
    for k in base:
        nb = [j for j in tree.query_ball_point(locs[k], 5.0) if j != k]
        contam[k] = fV[nb].sum() / fV[k]
        if nb:
            nearest[k] = np.hypot(*(locs[nb] - locs[k]).T).min()
    semag = 1.0857 * fse / np.where(flux > 0, flux, np.nan)

    # ---- a. the colour law
    sel = base[(contam[base] < 0.3) & (nearest[base] > 1.5) & (semag[base] < 0.05)]
    dm = 22.5 - 2.5 * np.log10(flux[sel]) - V[sel]
    col = VI[sel]
    fb = fitb[sel]
    law = {}
    for deg in (0, 1, 2):
        c, s, _ = robust_poly(col[fb], dm[fb], deg)
        rv = dm[~fb] - np.polyval(c, col[~fb])
        law[deg] = dict(coef=c.tolist(), fit_sd=float(s), validate_median=float(np.median(rv)), validate_sd=float(mad(rv)))  # fmt: skip
        print(f"colour law degree {deg}: coef {np.round(c, 4).tolist()}; fit robust sd {s:.4f}; validate median {np.median(rv):+.4f}, robust sd {mad(rv):.4f}")  # fmt: skip
    c_all, s_all, _ = robust_poly(col, dm, 1)
    bs = block_bootstrap(blk[sel], lambda idx: robust_poly(col[idx], dm[idx], 1)[0])
    report["colour_law"] = dict(
        n=int(len(sel)), n_fit=int(fb.sum()), colour_range=[float(col.min()), float(col.max())],
        slope=float(c_all[0]), slope_se=float(bs[:, 0].std()),
        intercept=float(c_all[1]), intercept_se=float(bs[:, 1].std()),
        at_1=float(np.polyval(c_all, 1.0)), at_1_se=float(np.polyval(bs.T, 1.0).std()),
        at_2=float(np.polyval(c_all, 2.0)), at_2_se=float(np.polyval(bs.T, 2.0).std()),
        scatter=float(s_all), by_degree=law, old_constant=float(-2.5 * np.log10(mc.OLD_SCALE)),
    )  # fmt: skip
    L = report["colour_law"]
    print(f"r_SDSS - V = {L['intercept']:.4f} ({L['intercept_se']:.4f}) + {L['slope']:.4f} ({L['slope_se']:.4f}) (V - I); n = {L['n']}, V-I {L['colour_range'][0]:.2f}..{L['colour_range'][1]:.2f}; at V-I = 1: {L['at_1']:+.4f} ({L['at_1_se']:.4f}); at 2: {L['at_2']:+.4f} ({L['at_2_se']:.4f}); the old flux scale assumed {L['old_constant']:+.3f} for every star")  # fmt: skip

    # scatter of the conversion itself: what is left of the residual scatter of
    # bright stars after removing their measurement noise (instrument noise
    # only, so this is an upper bound on the truth's own error)
    res = dm - np.polyval(c_all, col)
    br = V[sel] < 19
    meas = float(np.median(semag[sel][br] ** 2))
    L["intrinsic_sd"] = float(np.sqrt(max(mad(res[br]) ** 2 - meas, 0.0)))
    L["bright_n"], L["bright_sd"], L["bright_meas_sd"] = int(br.sum()), float(mad(res[br])), float(np.sqrt(meas))  # fmt: skip
    print(f"stars with V < 19 (n = {br.sum()}): robust sd about the law {mad(res[br]):.4f} mag, median measurement sd {np.sqrt(meas):.4f}, so conversion scatter <= {L['intrinsic_sd']:.4f} mag")  # fmt: skip
    with open(os.path.join(HERE, "data", "colour_law_step1.json"), "w") as f:
        json.dump(dict(intercept=L["intercept"], slope=L["slope"], cap=1.7, intrinsic_sd=L["intrinsic_sd"],
                       colour_range=L["colour_range"], psf="SDSS pipeline PSF, unit sum over its 51 x 51 image"), f, indent=1)  # fmt: skip

    def law_mag(v, vi):
        return v + L["intercept"] + L["slope"] * vi

    # ---- a'. faint stars in groups, on the two halves of the field
    N = len(T["V"])
    tied = np.full(N, -1)
    meta = []
    for a, b in zip(GROUP_EDGES[:-1], GROUP_EDGES[1:]):
        s = valid & (V >= a) & (V < b) & ~T["saturated"][:n]
        med = np.median(VI[s])
        for side in (0, 1):
            g = s & ((VI < med) if side == 0 else (VI >= med))
            tied[:n][g] = len(meta)
            meta.append(dict(V=[a, b], n=int(g.sum()), VI=float(np.median(VI[g]))))
    Tg = mc.star_table(S, fV)
    free_g = (np.nan_to_num(Tg["V"], nan=0) < 19) | Tg["saturated"]
    for half, pm in (("fit", S["pix"] & S["fit_block"]), ("validate", S["pix"] & ~S["fit_block"])):  # fmt: skip
        og = mc.fit(S, Tg, psf, free_g, bg="block", pix=pm, tied=tied)
        for g, m in enumerate(meta):
            m[half] = float(-2.5 * np.log10(og["scale"][g])) if og["scale"][g] > 0 else None  # fmt: skip
    print("faint stars in groups: r_SDSS - V from the fit half, the validate half, and the colour law")  # fmt: skip
    for m in meta:
        m["law"] = float(L["intercept"] + L["slope"] * m["VI"])
        f = lambda v: "   none" if v is None else f"{v:+7.3f}"  # noqa: E731
        print(f"   V {m['V'][0]}-{m['V'][1]}, V-I {m['VI']:.2f}, n = {m['n']:4d}: {f(m['fit'])} {f(m['validate'])}   law {m['law']:+.3f}")  # fmt: skip
    report["groups"] = meta

    # ---- b. astrometry
    sh = o["shift"][:n]
    ok = np.isfinite(sh).all(1) & (cover > 0.9) & (contam < 0.3) & (nearest > 1.5) & (V < 18.2)  # fmt: skip
    s = np.nonzero(ok)[0]
    X = np.column_stack([np.ones(len(s)), (locs[s, 0] - 1060) / 100, (locs[s, 1] - 1808) / 100])  # fmt: skip
    astro = dict(n=int(len(s)), reference="row 1060, col 1808 (the target's centre)")
    for ax, name in ((0, "row"), (1, "col")):
        yv = sh[s, ax]
        keep = np.abs(yv - np.median(yv)) < 3 * mad(yv)
        co = np.linalg.lstsq(X[keep], yv[keep], rcond=None)[0]
        kk = np.nonzero(keep)[0]
        bsa = block_bootstrap(blk[s][kk], lambda idx: np.linalg.lstsq(X[kk][idx], yv[kk][idx], rcond=None)[0])  # fmt: skip
        astro[name] = dict(offset=float(co[0]), per_100_rows=float(co[1]), per_100_cols=float(co[2]), se=bsa.std(0).tolist(), star_sd=float(mad(yv)))  # fmt: skip
        print(f"position offset in {name}: {co[0]:+.4f} ({bsa[:, 0].std():.4f}) at the target's centre, {co[1]:+.4f} ({bsa[:, 1].std():.4f}) per 100 rows, {co[2]:+.4f} ({bsa[:, 2].std():.4f}) per 100 cols; star-to-star robust sd {mad(yv):.3f} px (n = {keep.sum()})")  # fmt: skip
    report["astrometry"] = astro

    # ---- c. counts per magnitude bin, in the unit the sampler reports
    i, j = np.floor(locs[:, 0]).astype(int), np.floor(locs[:, 1]).astype(int)
    on = valid & (j >= 0) & (j < S["pix"].shape[1]) & (i >= 0) & (i < S["pix"].shape[0])
    outside = on.copy()
    outside[on] &= ~rg.forbidden()[i[on], j[on]]
    off = 2.5 * np.log10(mc.OLD_SCALE)  # the sampler's magnitudes are r + this
    a = np.histogram(V[outside], MAG_EDGES)[0]
    bins = dict(edges=MAG_EDGES, V=a.tolist())
    for key, vi in (("law", VI), ("law_capped", np.minimum(VI, 1.7))):
        b = np.histogram(law_mag(V, vi)[outside] + off, MAG_EDGES)[0]
        bins[key] = b.tolist()
        bins[key + "_ratio"] = (b / a).round(3).tolist()
        bins[key + "_total_ratio"] = float(b.sum() / a.sum())
    report["bins"] = bins
    print(f"catalog stars per bin {MAG_EDGES}, outside the target: scored as now (V) {bins['V']}; as the image has them {bins['law']} (ratio {bins['law_ratio']}, total {bins['law_total_ratio']:.3f}); without extrapolating past V-I = 1.7: ratio {bins['law_capped_ratio']}, total {bins['law_capped_total_ratio']:.3f}")  # fmt: skip

    # ---- d. completeness
    pred = np.where(valid, 10 ** ((22.5 - law_mag(np.minimum(V, 40), VI)) / 2.5), 0.0)
    T2 = mc.star_table(S, pred)
    o2 = mc.fit(S, T2, psf, np.nan_to_num(T2["V"], nan=0) < 23, bg="block")
    pr, pc = o2["pix"]
    F = S["F"]
    R, C = F["counts"].shape
    d = o2["y"] - o2["rate"]
    Z = np.zeros((R, C))
    Z[pr, pc] = d / np.sqrt(o2["var"])
    D = np.zeros((R, C))
    D[pr, pc] = d
    sm = ndimage.uniform_filter(Z, 5) * 5
    lab, nl = ndimage.label(sm > 8)
    sat_locs = T2["locs"][T2["saturated"]]
    extra = []
    for cy, cx in ndimage.center_of_mass(sm.clip(0), lab, range(1, nl + 1)):
        cy, cx = cy + 0.5, cx + 0.5
        Y, X_ = np.mgrid[int(cy) - 9 : int(cy) + 10, int(cx) - 9 : int(cx) + 10]
        okb = (Y >= 0) & (Y < R) & (X_ >= 0) & (X_ < C)
        ap = (np.hypot(Y + 0.5 - cy, X_ + 0.5 - cx) <= 6) & okb
        f = D[Y[ap], X_[ap]].sum() * F["calib"][int(cx)]
        dn = np.hypot(locs[:, 0] - cy, locs[:, 1] - cx)
        # a source of its own: no catalog star brighter than V = 24 within 3
        # px, and not the residue of a bright neighbour's PSF (its light is
        # more than 5% of the catalog light within 6 px)
        lone = dn[valid & (V < 24)].min() > 3 and f > 0.05 * pred[dn < 6].sum()
        if lone and np.hypot(sat_locs[:, 0] - cy, sat_locs[:, 1] - cx).min() > 40 and f > 0:  # fmt: skip
            extra.append(dict(loc=[float(cy), float(cx)], mag=float(22.5 - 2.5 * np.log10(f)), flux=float(f)))  # fmt: skip
    extra.sort(key=lambda e: e["mag"])
    sel2 = valid & (V >= 14.5) & (V < 19) & ~T["saturated"][:n] & (cover > 0.97) & (nearest > 2.5) & (contam < 1)  # fmt: skip
    ratio = o2["flux"][:n][sel2] / pred[sel2]
    area = int(S["pix"].sum())
    report["completeness"] = dict(
        light_without_catalog_star=extra[:40],
        n_brighter_than_22=int(sum(e["mag"] < 22 for e in extra)),
        bright_catalog_stars_checked=int(sel2.sum()),
        bright_catalog_stars_without_light=int((ratio < 0.3).sum()),
        fitted_over_predicted_median=float(np.median(ratio)),
        catalog_stars_under_24_in_area=int((outside & (V < 24)).sum()),
        area=area,
    )
    Cn = report["completeness"]
    print(f"compact light with no catalog star (V < 24) within 3 px that is not a bright neighbour's residue (and > 40 px from saturated stars): {len(extra)} blobs, {Cn['n_brighter_than_22']} brighter than mag 22 (brightest: {[round(e['mag'], 1) for e in extra[:6]]}); bright catalog stars with no light: {Cn['bright_catalog_stars_without_light']} of {Cn['bright_catalog_stars_checked']}")  # fmt: skip

    # bright catalog stars with no light at their position are dropped from the truth
    with open(os.path.join(HERE, "data", "phantoms.json"), "w") as f:
        json.dump([dict(loc=locs[k].tolist(), V=float(V[k])) for k in np.nonzero(sel2)[0][ratio < 0.3]], f, indent=1)  # fmt: skip
    # sources bright enough to matter are added to the star list of later steps
    with open(os.path.join(HERE, "data", "uncatalogued.json"), "w") as f:
        json.dump([e for e in extra if e["mag"] < 21], f, indent=1)
    with open(os.path.join(OUT, "step1.json"), "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(OUT, "step1.pkl"), "wb") as f:
        pickle.dump(dict(sel=sel, dm=dm, col=col, fb=fb, V=V[sel], shift=sh[s], shift_locs=locs[s], meta=meta, law=L), f)  # fmt: skip
    figure(
        report, dict(dm=dm, col=col, fb=fb, V=V[sel], shift=sh[s], shift_locs=locs[s])
    )


def figure(rep, d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, blue, orange, grey = "#33373d", "#2f6fb0", "#c8642a", "#9aa0a8"
    L = rep["colour_law"]
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))
    a = ax[0]
    a.scatter(d["col"][d["fb"]], d["dm"][d["fb"]], s=8, color=blue, alpha=0.6, linewidths=0, label="fit blocks")  # fmt: skip
    a.scatter(d["col"][~d["fb"]], d["dm"][~d["fb"]], s=8, color=orange, alpha=0.6, linewidths=0, label="validate blocks")  # fmt: skip
    x = np.linspace(0.4, 2.6, 50)
    a.plot(x, L["intercept"] + L["slope"] * x, color=ink, lw=1.5, label="fitted law")
    a.axhline(L["old_constant"], color=grey, ls="--", lw=1.2, label="constant built into the old flux scale")  # fmt: skip
    gx = [m["VI"] for m in rep["groups"] if m["V"][0] < 24]
    for half, mk in (("fit", "^"), ("validate", "v")):
        gy = [m[half] if m[half] is not None else np.nan for m in rep["groups"] if m["V"][0] < 24]  # fmt: skip
        a.scatter(gx, gy, marker=mk, s=42, facecolors="none", edgecolors=ink, linewidths=1.1, label=f"faint-star groups, {half} half")  # fmt: skip
    a.set_ylim(-1.0, 0.4)
    a.set_xlabel("V - I (Hubble catalog)")
    a.set_ylabel("r measured on the SDSS image  -  V")
    a.set_title("the catalog magnitude is V, not r", fontsize=10)
    a.legend(fontsize=7, frameon=False, loc="lower left")
    a = ax[1]
    res = d["dm"] - (L["intercept"] + L["slope"] * d["col"])
    a.scatter(d["V"], res, s=8, color=blue, alpha=0.5, linewidths=0)
    a.axhline(0, color=ink, lw=1)
    a.set_ylim(-0.5, 0.5)
    a.set_xlabel("V")
    a.set_ylabel("residual from the colour law (mag)")
    a.set_title("scatter about the law grows for fainter stars", fontsize=10)
    a = ax[2]
    e = rep["bins"]["edges"]
    xs = np.arange(len(e) - 1)
    a.bar(xs - 0.2, rep["bins"]["V"], 0.38, color=grey, label="as scored now (V)")
    a.bar(xs + 0.2, rep["bins"]["law"], 0.38, color=blue, label="as the image has them (r, sampler's unit)")  # fmt: skip
    a.set_xticks(xs, [f"{p}-{q}" for p, q in zip(e[:-1], e[1:])], fontsize=8)
    a.set_xlabel("magnitude bin")
    a.set_ylabel("catalog stars outside the target")
    a.set_title("the mismatch alone shifts counts between bins", fontsize=10)
    a.legend(fontsize=7, frameon=False)
    a = ax[3]
    sc = a.scatter(d["shift_locs"][:, 1], d["shift"][:, 1], s=9, color=blue, alpha=0.6, linewidths=0, label="column offset")  # fmt: skip
    a.scatter(d["shift_locs"][:, 1], d["shift"][:, 0], s=9, color=orange, alpha=0.6, linewidths=0, label="row offset")  # fmt: skip
    a.axhline(0, color=ink, lw=1)
    a.set_ylim(-0.3, 0.3)
    a.set_xlabel("frame column")
    a.set_ylabel("SDSS position - catalog position (px)")
    a.set_title("positions agree to a few hundredths of a pixel", fontsize=10)
    a.legend(fontsize=7, frameon=False)
    del sc
    for a in ax:
        a.tick_params(labelsize=8, colors=ink)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.suptitle("Step 1: checking the Hubble-derived truth against the SDSS image (pixels outside the target only)", fontsize=11, color=ink)  # fmt: skip
    fig.tight_layout()
    path = os.path.join(HERE, "results", "figures", "misspec_step1.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
