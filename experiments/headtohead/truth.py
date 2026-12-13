#!/usr/bin/env python
"""Hubble (HST/ACS) catalogs for the real M71 regions.

Reproduces the coordinate transform of experiments/deprecated/m71_checkerboard_v1/m71.ipynb (the source of
experiments/m71/data/legacy/*): RA/Dec -> SDSS r-band pixel coordinates of frame
6895-3-0052 via its WCS (origin 0, then +0.5 so that (0, 0) is the corner of
the lower-left pixel), row-column order, relative to the 320x160 region with
lower-left corner (row 900, col 1728) that is experiments/m71/data/legacy/full_image.pt.

For each region of data/real.pt, keeps the stars inside the latent region
(the 16x16 region +/- layout.pad), in region coordinates, with magnitudes and
fluxes (nmgy). The magnitude cut used by the M71 case study (r < 24) is stored
as a flag; analyses compare detections to the true stars that are detectable
under the model (flux > flux_detection_threshold, inside the image).

Check: every region contains whole tiles of the 8x8 tile grid that
experiments/m71/data/legacy was built on; for those tiles among the stored ones
(patch_indices.pt), the catalog must match pruned_*_magcut.pt.

Writes data/real_truth.pt.
"""

import os
import sys

import numpy as np
import torch
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from common import load_config  # noqa: E402

HUBBLE = "/data/scratch/twhit/m71/hlsp_acsggct_hst_acs-wfc_ngc6838_r.rdviq.cal.adj.zpt"
FRAME = "/data/scratch/twhit/m71/6895/3/52/frame-r-006895-3-0052.fits"
ORIGIN = (900.0, 1728.0)  # (row, col) of full_image.pt in the SDSS frame
SHAPE = (320, 160)
MAG_CUT = 24.0
M71_DATA = os.path.join(os.path.dirname(__file__), "..", "m71", "data", "legacy")


def mag_to_nmgy(mag):
    return 10 ** ((22.5 - mag) / 2.5)


def full_catalog():
    """All Hubble stars in full_image.pt coordinates: locs [n, 2], mags [n]."""
    cat = np.loadtxt(HUBBLE, skiprows=3, usecols=(9, 21, 22))
    wcs = WCS(fits.open(FRAME)[0].header)
    col, row = wcs.all_world2pix(cat[:, 1], cat[:, 2], 0)
    locs = torch.stack(
        [torch.tensor(row) + 0.5 - ORIGIN[0], torch.tensor(col) + 0.5 - ORIGIN[1]], -1
    )
    # round-trip through flux exactly as the notebook does
    fluxes = mag_to_nmgy(torch.from_numpy(cat[:, 0]))
    mags = 22.5 - 2.5 * torch.log10(fluxes)
    return locs, mags, fluxes


def check_against_m71_tiles(locs, mags, origins, rd):
    """Compare with the per-tile catalogs of experiments/m71/data/legacy."""
    idx = torch.load(os.path.join(M71_DATA, "patch_indices.pt"))
    t_counts = torch.load(os.path.join(M71_DATA, "pruned_counts_magcut.pt"))
    t_locs = torch.load(os.path.join(M71_DATA, "pruned_locs_magcut.pt"))
    t_mags = torch.load(os.path.join(M71_DATA, "pruned_mags_magcut.pt"))
    td = 8
    checked = 0
    for k, (h, w) in enumerate(idx.tolist()):
        th, tw = h * td, w * td
        inside = [
            (r, c)
            for r, c in origins.tolist()
            if r <= th and th + td <= r + rd and c <= tw and tw + td <= c + rd
        ]
        if not inside:
            continue
        m = (
            (locs[:, 0] > th)
            & (locs[:, 0] < th + td)
            & (locs[:, 1] > tw)
            & (locs[:, 1] < tw + td)
            & (mags < MAG_CUT)
        )
        mine = sorted(
            zip(
                (locs[m] - torch.tensor([th, tw])).tolist(),
                mags[m].tolist(),
            ),
            key=lambda x: x[1],
        )
        n = int(t_counts[k])
        theirs = sorted(
            zip(t_locs[k, :n].tolist(), t_mags[k, :n].tolist()), key=lambda x: x[1]
        )
        assert len(mine) == len(theirs), (h, w, len(mine), len(theirs))
        for (la, ma), (lb, mb) in zip(mine, theirs):
            assert (
                abs(ma - mb) < 1e-4
                and max(abs(la[0] - lb[0]), abs(la[1] - lb[1])) < 1e-3
            ), (
                h,
                w,
                la,
                lb,
                ma,
                mb,
            )
        checked += 1
    return checked


def main():
    cfg = load_config()
    rd, pad = cfg.layout.region_dim, cfg.layout.pad
    real = torch.load(os.path.join(cfg.paths.data, "real.pt"))
    origins = real["origins"]
    locs, mags, fluxes = full_catalog()

    n_checked = check_against_m71_tiles(locs, mags, origins, rd)
    print(f"matches experiments/m71/data/legacy on {n_checked} contained tiles")
    assert n_checked > 0

    out = dict(locs=[], mags=[], fluxes=[], magcut=[], origins=origins, pad=pad)
    for r, c in origins.tolist():
        rel = locs - torch.tensor([float(r), float(c)])
        m = ((rel > -pad) & (rel < rd + pad)).all(-1)
        out["locs"].append(rel[m].float())
        out["mags"].append(mags[m].float())
        out["fluxes"].append(fluxes[m].float())
        out["magcut"].append(mags[m] < MAG_CUT)
    torch.save(out, os.path.join(cfg.paths.data, "real_truth.pt"))
    for i, (lc, f) in enumerate(zip(out["locs"], out["fluxes"])):
        inside = ((lc > 0) & (lc < rd)).all(-1)
        print(
            f"real{i}: {int(inside.sum())} Hubble stars in the region, "
            f"{int((inside & (out['mags'][i] < MAG_CUT)).sum())} with r < {MAG_CUT}"
        )


if __name__ == "__main__":
    main()
