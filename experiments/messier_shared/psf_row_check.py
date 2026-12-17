#!/usr/bin/env python
"""Does a PSF that depends on the frame row predict held-out pixels better
than the single PSF? A check of the fitted pixel model, outside the target.

    psf_row_check.py [--guess-law FILE]    (from the cluster's folder, after
                                            fit_pixel_model.py)

The analysis pixels are split in two by column (the cluster's PSF_ROW
"split": columns below the first value, and from the second value on). For
each part in turn the row terms (pixfit.fit_row_terms) are fitted on the
other part, starting from the stored model's core and wing, and both PSFs
are scored on the part left out: fluxes and positions are fitted there on
one pixel parity and the residuals taken on the other (fit_common.heldout).
The row dependence is therefore never fitted on the pixels it is scored on.
(The single core and the wing were fitted on all pixels; that is the same
for both PSFs.)

Both PSFs are scored with one noise variance, the proportional term fitted
to the single PSF's held-out residuals, which favours the single PSF.

The check passes if, in both parts, the gain in held-out log-likelihood is
more than twice its standard error (bootstrap of 32-pixel blocks, since
residuals near a star are correlated). Writes
results/analysis/psf_row_check.json; exits with status 1 if it fails.
"""

import argparse
import json
import os
import sys

import numpy as np
from scipy import spatial

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared import fit_common as mc  # noqa: E402
from messier_shared import pixfit as pf  # noqa: E402
from messier_shared import regions as rg  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402

BLOCK = 32
BRIGHT_V = 16.5  # stars whose cores the residuals are averaged about
CORE = 2.0  # pixels


def heldout(S, T, tied, free, shift, core, w, part):
    hv = mc.heldout(S, T, tied, free, shift, core, w, None, part, fit_sat=False)
    return hv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guess-law", help="the conversion used for the first guesses of the fluxes (default: data/colour_law.json)")  # fmt: skip
    args = ap.parse_args()
    row = mc.psf_row()
    if row is None:
        raise SystemExit("the cluster's field.py sets no PSF_ROW")
    lo, hi = cluster.field().PSF_ROW["split"]
    with open(args.guess_law or cluster.data("colour_law.json")) as fh:
        guess = json.load(fh)
    S, T, tied, free, shift = mc.setup(guess)
    F = S["F"]
    model = rd.pixel_model()
    single, w = pf.SplineCore(model["core_coef"]), model["wing"]
    cols = np.arange(S["pix"].shape[1])[None, :]
    parts = dict(A=np.broadcast_to(cols < lo, S["pix"].shape), B=np.broadcast_to(cols >= hi, S["pix"].shape))  # fmt: skip
    V = np.nan_to_num(T["V"], nan=99.0)
    tree = spatial.cKDTree(T["locs"][(V < BRIGHT_V) & ~T["saturated"]])
    bands = np.linspace(row["range"][0], row["range"][1], 6)
    rep = dict(range=list(row["range"]), degree=row["degree"], split=[lo, hi], parts={})
    ok = True
    for test, train in (("A", "B"), ("B", "A")):
        pix = S["pix"] & parts[train]
        rg.check_allowed(pix)
        mc.log(f"row terms fitted on part {train} ({int(pix.sum())} pixels), scored on part {test} ({int((S['pix'] & parts[test]).sum())} pixels)")  # fmt: skip
        rc, _, _ = pf.fit_row_terms(S, T, single, w, pix, free, tied, shift, T["locs"], row["range"], row["degree"], log=mc.log)  # fmt: skip
        h0 = heldout(S, T, tied, free, shift, single, w, parts[test])
        h1 = heldout(S, T, tied, free, shift, rc, w, parts[test])
        assert (h0["row"] == h1["row"]).all() and (h0["col"] == h1["col"]).all()
        c = pf.fit_noise(h0["d"], h0["rate"], h0["star"], F["gain"], F["dark_variance"], "prop")["c"]  # fmt: skip
        ll = [pf.gauss_ll(h["d"], pf.variance(h["rate"], h["star"], F["gain"], F["dark_variance"], 0.0, c)) for h in (h0, h1)]  # fmt: skip
        chi = [float(np.mean(h["d"] ** 2 / pf.variance(h["rate"], h["star"], F["gain"], F["dark_variance"], 0.0, c))) for h in (h0, h1)]  # fmt: skip
        dl = ll[1] - ll[0]
        blk = (h0["row"] // BLOCK) * 1000 + h0["col"] // BLOCK
        ub, inv = np.unique(blk, return_inverse=True)
        sb, nb = np.bincount(inv, dl), np.bincount(inv)
        rng = np.random.default_rng(0)
        boot = [sb[i].sum() / nb[i].sum() for i in (rng.integers(0, len(ub), len(ub)) for _ in range(1000))]  # fmt: skip
        gain, se = 1000 * float(dl.mean()), 1000 * float(np.std(boot))
        dist = tree.query(np.column_stack([h0["row"] + 0.5, h0["col"] + 0.5]))[0]
        res = []
        for a, b in zip(bands[:-1], bands[1:]):
            s = (h0["row"] >= a) & (h0["row"] < b) & (dist < CORE)
            res.append(dict(rows=[float(a), float(b)], n=int(s.sum()), single=float(h0["d"][s].mean()) if s.sum() > 20 else None, row=float(h1["d"][s].mean()) if s.sum() > 20 else None))  # fmt: skip
        passed = gain > 2 * se
        ok &= passed
        rep["parts"][test] = dict(theta=rc.theta.tolist(), n=int(len(dl)), noise_c=float(c), chi2_single=chi[0], chi2_row=chi[1], gain_per_1000=gain, se=se, blocks=int(len(ub)), core_residual=res, passed=bool(passed))  # fmt: skip
        mc.log(f"   part {test}: {len(dl)} held-out pixels, noise term {c:.4f}; chi2/n single {chi[0]:.4f}, row-dependent {chi[1]:.4f}; gain in log-likelihood per 1000 pixels {gain:+.2f} (se {se:.2f}): {'pass' if passed else 'FAIL'}")  # fmt: skip
        mc.log(f"   mean held-out residual (counts) within {CORE:.0f} px of stars with V < {BRIGHT_V}, by row band:")  # fmt: skip
        for e in res:
            if e["single"] is not None:
                mc.log(f"      rows {e['rows'][0]:.0f}-{e['rows'][1]:.0f} (n {e['n']}): single {e['single']:+8.1f}, row-dependent {e['row']:+8.1f}")  # fmt: skip
    ta, tb = (np.array(rep["parts"][k]["theta"]) for k in "AB")
    at = np.linspace(row["range"][0], row["range"][1], 5)
    amp = [pf.RowCore(single.coef, t, row["range"]).amplitudes(at) for t in (ta, tb)]
    rep["amplitudes"] = dict(rows=at.tolist(), fitted_on_B=amp[0].tolist(), fitted_on_A=amp[1].tolist())  # fmt: skip
    mc.log("amplitudes of the three terms at rows " + " ".join(f"{r:.0f}" for r in at))
    for name, a in zip(("fitted on B", "fitted on A"), amp):
        for k, term in enumerate(("rows", "cols", "tilt")):
            mc.log(f"   {name}, {term}: " + " ".join(f"{v:+.4f}" for v in a[:, k]))
    rep["passed"] = bool(ok)
    with open(cluster.results("analysis", "psf_row_check.json"), "w") as f:
        json.dump(rep, f, indent=1)
    mc.log("PASSED" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
