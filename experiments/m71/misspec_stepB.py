#!/usr/bin/env python
"""Misspecification study, step B: build and select the pixel model.

Candidates (all fitted with the catalog's positions, outside the target):
  PSF     the deployed analytic PSF; the SDSS pipeline's; the pipeline's with
          far wings; an empirical PSF (spline core + wings); the analytic form
          refitted to the empirical PSF, with wings
  noise   the deployed model's; the instrument's; instrument + proportional
          term; + a floor; the same with Student-t errors

Global parameters (PSF shape, wings, noise parameters) come from "fit" blocks.
Each candidate is scored by the log-likelihood of pixels it has not seen: in
"validate" blocks, star fluxes are fitted on the pixels of one parity of
(row + col) and the other parity is scored, and vice versa. Differences
between candidates get block-bootstrap intervals.

Writes results/analysis/stepB.json, stepB_resid.pkl and
data/pixel_model_candidates.pkl (reused with --reuse). The chosen model is
refitted on all pixels by messier_shared/fit_pixel_model.py.
"""

import json
import os
import pickle
import sys

import numpy as np
import torch
from scipy import spatial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402

cluster.use(os.path.dirname(os.path.abspath(__file__)))  # an M71 script
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import common  # noqa: E402
from messier_shared import fit_common as mc  # noqa: E402
from messier_shared.fit_common import heldout, log, mad, setup  # noqa: E402
from messier_shared import photometry as ph  # noqa: E402
from messier_shared import pixfit as pf  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "analysis")
FREE_V, SHIFT_V = mc.FREE_V, mc.SHIFT_V
FAR = 60


def main():
    os.makedirs(OUT, exist_ok=True)
    S, T, tied, free, shift = setup()
    F = S["F"]
    g, dv = F["gain"], F["dark_variance"]
    params = common.load_params("params")
    fitb, valb = S["fit_block"], ~S["fit_block"]
    pix_fit = S["pix"] & fitb
    log(f"pixels: fit {pix_fit.sum()}, validate {(S['pix'] & valb).sum()}; free stars V < {FREE_V}: {free.sum()}; tied groups: {tied.max() + 1}")  # fmt: skip

    dep16, dep32 = ph.AnalyticPsf(params, 16), ph.AnalyticPsf(params, 32)
    kl = ph.KLPsfRenderer()
    means = {"deployed PSF": (dep16, None, dep32), "SDSS PSF": (kl, None, None)}
    cand_path = os.path.join(HERE, "data", "pixel_model_candidates.pkl")
    if "--reuse" in sys.argv and os.path.exists(cand_path):
        with open(cand_path, "rb") as f:
            Cd = pickle.load(f)
        emp, w_emp, th = (
            pf.SplineCore(Cd["empirical_coef"]),
            Cd["empirical_w"],
            Cd["analytic_params"],
        )
        w_sdss, w_ana = Cd["sdss_w"], Cd["analytic_w"]
        ana = ph.AnalyticPsf(
            {**params, "psf_params": torch.tensor(th, dtype=torch.float32)}, 16
        )
        log("reusing the fitted PSF candidates")
    else:
        log("wings for the SDSS PSF")
        w_sdss = pf.fit_wing(S, T, kl, pix_fit, free, tied, shift=shift, log=log)
        log("empirical PSF")
        core0 = pf.SplineCore.from_image(kl.kl.at(1000, 1800), 9)
        emp, w_emp, _ = pf.fit_empirical(
            S, T, core0, pix_fit, free, tied, shift, log=log
        )
        th, err = pf.fit_analytic(emp, w_emp)
        log(f"analytic form fitted to the empirical PSF: {np.round(th, 4).tolist()} (deployed: {np.round(np.asarray(params['psf_params']), 4).tolist()}); rms misfit {100 * err:.2f}% of the peak")  # fmt: skip
        ana = ph.AnalyticPsf(
            {**params, "psf_params": torch.tensor(th, dtype=torch.float32)}, 16
        )
        log("wings for the refitted analytic PSF")
        w_ana = pf.fit_wing(S, T, ana, pix_fit, free, tied, shift=shift, log=log)
        with open(cand_path, "wb") as f:
            pickle.dump(dict(knots=pf.KNOTS, empirical_coef=emp.coef, empirical_w=w_emp, sdss_w=w_sdss, analytic_params=th, analytic_w=w_ana), f)  # fmt: skip
    means["SDSS PSF + wings"] = (kl, w_sdss, None)
    means["empirical PSF + wings"] = (emp, w_emp, None)
    means["refitted analytic PSF + wings"] = (ana, w_ana, None)

    sat_tree = spatial.cKDTree(T["locs"][T["saturated"]])
    rep = dict(means={}, free_stars=int(free.sum()))
    ll_pix = {}
    resid = {}
    blocks_val = None
    for name, (core, w, sat_core) in means.items():
        log(f"scoring: {name}")
        hf = heldout(S, T, tied, free, shift, core, w, sat_core, fitb)
        noise = {k: pf.fit_noise(hf["d"], hf["rate"], hf["star"], g, dv, k) for k in ("prop", "floor+prop", "t")}  # fmt: skip
        hv = heldout(S, T, tied, free, shift, core, w, sat_core, valb)
        d, rate, star = hv["d"], hv["rate"], hv["star"]
        resid[name] = dict(fit=hf, validate=hv)
        inst = pf.variance(rate, star, g, dv)
        cand = {
            "deployed noise": pf.gauss_ll(
                d,
                params["noise_additive"]
                + params["noise_multiplicative"] * rate.clip(1),
            ),  # fmt: skip
            "instrument": pf.gauss_ll(d, inst),
            "instrument + proportional": pf.gauss_ll(
                d, pf.variance(rate, star, g, dv, 0.0, noise["prop"]["c"])
            ),  # fmt: skip
            "instrument + floor + proportional": pf.gauss_ll(
                d,
                pf.variance(
                    rate,
                    star,
                    g,
                    dv,
                    noise["floor+prop"]["s0"],
                    noise["floor+prop"]["c"],
                ),
            ),  # fmt: skip
            "Student-t": pf.t_ll(
                d,
                pf.variance(rate, star, g, dv, noise["t"]["s0"], noise["t"]["c"]),
                noise["t"]["nu"],
            ),  # fmt: skip
        }
        blk = S["block"][hv["row"], hv["col"]]
        far = (
            sat_tree.query(np.column_stack([hv["row"] + 0.5, hv["col"] + 0.5]))[0]
            >= FAR
        )
        if blocks_val is None:
            blocks_val = dict(blk=blk, far=far, row=hv["row"], col=hv["col"])
        assert np.array_equal(blocks_val["row"], hv["row"])
        z = d / np.sqrt(pf.variance(rate, star, g, dv, noise["floor+prop"]["s0"], noise["floor+prop"]["c"]))  # fmt: skip
        rep["means"][name] = dict(
            noise=noise,
            ll={k: float(v.mean()) for k, v in cand.items()},
            ll_far={k: float(v[far].mean()) for k, v in cand.items()},
            ll_near={k: float(v[~far].mean()) for k, v in cand.items()},
            z=dict(
                robust_sd=float(mad(z)),
                sd=float(z.std()),
                over3=float((np.abs(z) > 3).mean()),
                over5=float((np.abs(z) > 5).mean()),
            ),  # fmt: skip
        )
        for k, v in cand.items():
            ll_pix[(name, k)] = v
        m = rep["means"][name]
        log(f"   noise fitted on fit blocks: prop c = {noise['prop']['c']:.4f}; floor+prop s0 = {noise['floor+prop']['s0']:.2f}, c = {noise['floor+prop']['c']:.4f}; t: s0 = {noise['t']['s0']:.2f}, c = {noise['t']['c']:.4f}, nu = {noise['t']['nu']:.2f}")  # fmt: skip
        log("   held-out log-likelihood per pixel (validate blocks): " + "; ".join(f"{k}: {v:.3f}" for k, v in m["ll"].items()))  # fmt: skip
        log(f"   standardised residuals under floor+prop: robust sd {m['z']['robust_sd']:.3f}, sd {m['z']['sd']:.3f}, |z|>3: {m['z']['over3']:.4f} (Gaussian 0.0027), |z|>5: {m['z']['over5']:.5f}")  # fmt: skip

    # block-bootstrap intervals on differences
    blk, far = blocks_val["blk"], blocks_val["far"]
    ub = np.unique(blk)
    onehot = (blk[:, None] == ub[None, :]).astype(float)
    cnt = onehot.sum(0)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(ub), (2000, len(ub)))

    def diff(a, b, sel=None):
        dd = ll_pix[a] - ll_pix[b]
        oh, c = (onehot, cnt) if sel is None else (onehot * sel[:, None], (onehot * sel[:, None]).sum(0))  # fmt: skip
        sums = dd @ oh
        bs = sums[draws].sum(1) / np.maximum(c[draws].sum(1), 1)
        return float(sums.sum() / c.sum()), float(bs.std())

    rep["blocks"] = int(len(ub))
    rep["comparisons"] = []
    ref_noise = "instrument + floor + proportional"
    pairs = [
        ((m, ref_noise), ("SDSS PSF", ref_noise)) for m in means if m != "SDSS PSF"
    ]
    pairs += [(("empirical PSF + wings", ref_noise), ("SDSS PSF + wings", ref_noise)),
              (("empirical PSF + wings", ref_noise), ("refitted analytic PSF + wings", ref_noise))]  # fmt: skip
    for m in ("empirical PSF + wings", "deployed PSF"):
        pairs += [((m, k), (m, "deployed noise")) for k in ("instrument", "instrument + proportional", ref_noise, "Student-t")]  # fmt: skip
        pairs += [((m, "Student-t"), (m, ref_noise)), ((m, ref_noise), (m, "instrument + proportional"))]  # fmt: skip
    pairs += [
        (("empirical PSF + wings", ref_noise), ("deployed PSF", "deployed noise"))
    ]
    log(f"differences in held-out log-likelihood per pixel, with block-bootstrap se ({len(ub)} validate blocks); all / far from saturated stars / near")  # fmt: skip
    for a, b in pairs:
        r = [diff(a, b), diff(a, b, far), diff(a, b, ~far)]
        rep["comparisons"].append(
            dict(a=list(a), b=list(b), all=r[0], far=r[1], near=r[2])
        )
        log(f"   [{a[0]} | {a[1]}] - [{b[0]} | {b[1]}]: " + " / ".join(f"{e:+.3f} ({s:.3f})" for e, s in r))  # fmt: skip

    with open(os.path.join(OUT, "stepB.json"), "w") as f:
        json.dump(rep, f, indent=1)
    with open(os.path.join(OUT, "stepB_resid.pkl"), "wb") as f:
        pickle.dump(resid, f)
    log("done")


if __name__ == "__main__":
    main()
