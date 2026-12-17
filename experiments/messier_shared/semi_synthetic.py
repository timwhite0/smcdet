#!/usr/bin/env python
"""The target's semi-synthetic image: the Hubble catalog's stars, drawn under
the sampler's own image model.

    semi_synthetic.py build     writes data/datasets/semi_target.pt (or the
                                cluster's SEMI_DATA; refuses to overwrite)
    semi_synthetic.py check     the image against the model, the mask and the
                                star list against the real target's

Synthetic images test the sampler where prior and image model both hold; the
real target tests it where neither need hold. Here only the image model holds:

    semi-synthetic - synthetic   the real star field is not a draw of the prior
    real - semi-synthetic        the image model, the conversion of the Hubble
                                 fluxes, and stars missing from the catalog or
                                 fainter than the flux limit

Stars: every catalog star ("law" conversion) at least as bright as the prior's
flux limit, over the target and PAD pixels around it. The saturated stars
(regions_data.saturated_table) are drawn with the fluxes the preparation takes
as known. Fainter stars are left out: in the model their light is part of the
background, which is constant and that of study.PARAMS.

The image is prepared as build_synthetic prepares one (the sky handed to the
preparation is the constant background), with the real target's flags.

A diagnostic made after the target runs: nothing is fitted or chosen with it.
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared import common  # noqa: E402
from messier_shared import regions as rg  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402
from messier_shared.study import PARAMS, TARGET_DATA  # noqa: E402

NAME, SEED = cluster.named("SEMI_DATA"), 9000


def path(name):
    return os.path.join(rd.OUT, f"{name}.pt")


def load(name):
    return torch.load(path(name), map_location="cpu", weights_only=False)


def saturated(locs, sat_locs):
    """Which stars are in the table of saturated stars (same coordinates)."""
    out = np.zeros(len(locs), bool)
    for s in sat_locs:
        out |= np.abs(locs - s).max(1) < 1e-6
    return out


def build():
    if os.path.exists(path(NAME)):
        raise SystemExit(f"{path(NAME)} exists; not overwriting")
    rect = tuple(int(x) for x in rg.TEST)
    model, params, radius = rd.pixel_model(), common.load_params(PARAMS), rd.patch_radius()  # fmt: skip
    level = float(params["background"])
    _, _, sat, bad = rd.frame_padded(rect, model, params, allow_target=True)
    shape = sat.shape
    # the catalog over the padded image, in its coordinates
    st = rd.stars_near(rect, rd.PAD)
    locs, flux = st["locs"] + rd.PAD, st["flux"]
    sl, sf = rd.saturated_table(model)
    sl = sl - np.array([rect[0] - rd.PAD, rect[2] - rd.PAD], dtype=np.float64)
    is_sat = saturated(locs, sl)
    keep = ~is_sat & (flux >= params["flux_lower"])
    # the saturated stars new_prep subtracts, with the same light
    near = ((sl > -rd.PAD) & (sl < np.array(shape) + rd.PAD)).all(1)
    row0 = rect[0] - rd.PAD  # the frame row of the padded image's first row
    known = np.tensordot(sf[near] * model["counts_per_nmgy"], rd.star_light(model, sl[near], shape, row0), 1)  # fmt: skip
    rng = np.random.default_rng(SEED)
    image, _ = rd.render_new(locs[keep], flux[keep], shape, model, level, rng, known=known, row0=row0)  # fmt: skip
    sky = np.full(shape, level - model["background_offset"])
    valid, fixed, lv, info = rd.new_prep(image, sky, sat, bad, model, sl, sf, radius=radius, row0=row0)  # fmt: skip
    assert abs(lv - level) < 1e-9
    inner = (slice(rd.PAD, -rd.PAD), slice(rd.PAD, -rd.PAD))
    d = dict(name=NAME, rect=rect, world="semi", seed=SEED, params=PARAMS, model="new",
             image=torch.from_numpy(image[inner].astype(np.float32)), valid=torch.from_numpy(valid),
             fixed_light=torch.from_numpy(fixed.astype(np.float32)), psf_radius=radius or model["psf_radius"],
             truths=rd.truths(rect), flux_to_r=1.0, flux_lower_r=float(params["flux_lower"]),
             params_override=dict(background=lv, **rd.row_offset(model, rect[0])), sat_rule="mask", prep=info)  # fmt: skip
    rd._save(d, NAME)
    print(f"{NAME}: {tuple(d['image'].shape)}, {int(keep.sum())} stars drawn, {int(is_sat.sum())} saturated stars set aside ({int(near.sum())} drawn as known light), background {lv:.3f}")  # fmt: skip


def check():
    d, real = load(NAME), load(TARGET_DATA)
    params = common.load_params(d["params"])
    ok = True

    def report(label, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'ok' if cond else 'FAIL'}] {label}{': ' + detail if detail else ''}")

    for k in ("params", "psf_radius", "flux_to_r", "flux_lower_r", "sat_rule"):
        report(f"{k} equals the real target's", d[k] == real[k], str(d[k]))
    report("rectangle equals the real target's", tuple(d["rect"]) == tuple(real["rect"]), str(d["rect"]))  # fmt: skip
    a, b = d["params_override"]["background"], real["params_override"]["background"]
    report("background equals the real target's", abs(a - b) < 1e-9, f"{a:.3f}")
    report("mask equals the real target's", torch.equal(d["valid"], real["valid"]), f"{1 - d['valid'].double().mean():.4f} masked")  # fmt: skip
    t, u = d["truths"]["law"], real["truths"]["law"]
    report("star list equals the real target's", np.array_equal(t["locs"], u["locs"]) and np.array_equal(t["flux"], u["flux"]), f"{len(t['flux'])} stars")  # fmt: skip
    report("image and fixed light finite", bool(torch.isfinite(d["image"]).all() and torch.isfinite(d["fixed_light"]).all()))  # fmt: skip
    report("the image is not the real one", not torch.equal(d["image"], real["image"]))
    H, W = d["image"].shape
    valid = d["valid"].numpy()
    ins = ((t["locs"] >= 0) & (t["locs"] < np.array([H, W]))).all(1)
    i, j = np.floor(t["locs"][ins]).astype(int).T
    f = t["flux"][ins][valid[i, j]]
    report("no unmasked star above the prior's flux range", (f <= params["flux_upper"]).all(), f"{int((f >= params['flux_lower']).sum())} unmasked stars above the limit, brightest {f.max():.0f} of {params['flux_upper']:.0f}")  # fmt: skip
    # the image about the model's expectation for the stars it was drawn from
    sl, _ = rd.saturated_table(rd.pixel_model())
    drop = t["flux"] < params["flux_lower"]
    drop |= saturated(t["locs"] + np.array([d["rect"][0], d["rect"][2]]), sl)
    for name, e in (("semi-synthetic", d), ("real", real)):
        z = rd.residuals(e, params, drop)[e["valid"]].double()
        n = len(z)
        print(f"     {name}: standardised residuals mean {z.mean():+.4f} (se {1 / n**0.5:.4f}), sd {z.std():.4f}, beyond 4: {int((z.abs() > 4).sum())} of {n}")  # fmt: skip
        if e is d:
            report("residuals: mean within 0.05 of 0, sd within 3% of 1", abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.03)  # fmt: skip
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    if not ok:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "check"])
    dict(build=build, check=check)[ap.parse_args().what]()


if __name__ == "__main__":
    main()
