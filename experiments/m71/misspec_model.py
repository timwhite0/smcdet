#!/usr/bin/env python
"""Step D: the sampler's parameters under the chosen pixel model.

Pixel model: data/pixel_model.pkl (misspec_final.py): tabulated PSF, counts
per nanomaggy from the frame's calibration, instrument noise plus the
proportional term. The background level is set per region (pipeline sky +
the fitted offset), so the value stored here is only a default.

Prior, in SDSS r: the two-segment power law and the source density are refit
on the corrected catalog (truth.py, "law" conversion) over the same region as
fit_prior.py (Hubble footprint outside the target, away from saturated
stars). Flux limits: r = 24 (as before, but now in true r) to r = 13.5, above
the brightest unsaturated star.

Writes data/params_r.pkl and results/analysis/params_r.json.
"""

import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402

cluster.use(os.path.dirname(os.path.abspath(__file__)))  # an M71 script
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import common  # noqa: E402
from messier_shared import fit_prior as fp  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402
from messier_shared import sdss  # noqa: E402
from messier_shared import truth  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
UPPER_MAG = 13.5


def main():
    model = rd.pixel_model()
    old = common.load_params("params_broken")
    locs_h, mags_h, _ = common.hubble_catalog()
    shape = common.frame_shape()
    mask = fp.fit_region_mask(locs_h, mags_h, shape)
    area = int(mask.sum())
    lower, upper = float(common.mag_to_nmgy(common.DETECTION_MAG)), float(common.mag_to_nmgy(UPPER_MAG))  # fmt: skip
    rep = dict(fit_region_area=area, flux_lower=lower, flux_upper=upper)
    out = {}
    for v in truth.VERSIONS:
        c = truth.catalog(v)
        a, b = np.floor(c["locs"]).astype(int).T
        ok = (a >= 0) & (a < shape[0]) & (b >= 0) & (b < shape[1])
        inreg = np.zeros(len(a), bool)
        inreg[ok] = mask[a[ok], b[ok]]
        f = c["flux"][inreg & (c["flux"] >= lower)]
        n_over = int((f > upper).sum())
        f = f[f <= upper]
        a1, a2, brk, ll = fp.broken_pareto_mle(f, lower, upper)
        out[v] = dict(n=int(len(f)), over_upper=n_over, mu=len(f) / area, flux_alpha=float(a1), flux_alpha2=float(a2), flux_break=float(brk))  # fmt: skip
        print(f"{v}: {len(f)} stars with {lower:.4f} <= flux <= {upper:.0f} in {area} px^2 ({n_over} brighter): density {len(f) / area:.5f} per px^2; power law {a1:.4f} below {brk:.2f} nmgy (r = {22.5 - 2.5 * np.log10(brk):.2f}), {a2:.4f} above")  # fmt: skip
    rep["prior"] = out
    rep["old"] = {k: float(old[k]) for k in ("counts_rate", "flux_alpha", "flux_alpha2", "flux_break", "flux_lower", "flux_upper")}  # fmt: skip
    print(f"deployed prior (V as r): density {old['counts_rate']:.5f}; power law {old['flux_alpha']:.4f} below {old['flux_break']:.2f}, {old['flux_alpha2']:.4f} above")  # fmt: skip
    p = out["law"]
    F = sdss.load_frame()
    params = dict(
        flux_alpha=p["flux_alpha"], flux_alpha2=p["flux_alpha2"], flux_break=p["flux_break"],
        flux_lower=lower, flux_upper=upper, flux_detection_threshold=lower, counts_rate=p["mu"],
        background=float(np.median(F["sky"]) + model["background_offset"]),
        adu_per_nmgy=model["counts_per_nmgy"], psf_table=np.asarray(model["psf_table"], dtype=np.float32),
        psf_radius=model["psf_radius"], gain=float(model["gain"]), dark_variance=float(model["dark_variance"]),
        noise_c=float(model["noise_c"]),
    )  # fmt: skip
    with open(os.path.join(common.DATA, "params_r.pkl"), "wb") as f:
        pickle.dump(params, f)
    os.makedirs(os.path.join(HERE, "results", "analysis"), exist_ok=True)
    with open(os.path.join(HERE, "results", "analysis", "params_r.json"), "w") as f:
        json.dump(rep, f, indent=1)
    print("wrote data/params_r.pkl")


if __name__ == "__main__":
    main()
