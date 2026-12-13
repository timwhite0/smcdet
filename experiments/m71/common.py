"""Shared setup for cataloging the 320x160 M71 target region.

Coordinates: (row, col) pixel coordinates of SDSS frame 6895-3-0052 (r band),
with (0, 0) the corner of the first pixel, so pixel (i, j) covers
[i, i+1) x [j, j+1). The target region is rows [900, 1220), cols [1728, 1888)
of that frame (experiments/m71/data/legacy/full_image.pt).
"""

import os
import pickle

import numpy as np
import torch
from astropy.io import fits
from astropy.wcs import WCS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

# the downloaded SDSS files and Hubble catalog (see the README); set
# SMCDET_M71_DATA to the folder that holds them
M71_DATA = os.environ.get("SMCDET_M71_DATA", "/data/scratch/twhit/m71")
HUBBLE = os.path.join(M71_DATA, "hlsp_acsggct_hst_acs-wfc_ngc6838_r.rdviq.cal.adj.zpt")
FRAME = os.path.join(M71_DATA, "6895", "3", "52", "frame-r-006895-3-0052.fits")
# files of the first M71 experiments (kept untracked in data/legacy)
OLD_PARAMS = os.path.join(DATA, "legacy", "params.pkl")
TARGET_IMAGE = os.path.join(DATA, "legacy", "full_image.pt")

TARGET_ORIGIN = (900, 1728)  # (row, col) of the target's corner in the frame
TARGET_SHAPE = (320, 160)
LATENT_PAD = 4  # latent ring around the target (sources outside can light it)

DETECTION_MAG = 24.0  # stars brighter than this are the objects of inference
SATURATION_MAG = 14.0  # SDSS r-band saturation; brighter stars are masked


def mag_to_nmgy(mag):
    return 10 ** ((22.5 - np.asarray(mag, dtype=np.float64)) / 2.5)


def frame_shape():
    h = fits.open(FRAME)[0].header
    return int(h["NAXIS2"]), int(h["NAXIS1"])  # (rows, cols)


def hubble_catalog():
    """All Hubble stars in frame coordinates.

    Returns:
        locs [n, 2] float64 (row, col), mags [n], fluxes [n] (nmgy), as numpy
    """
    cat = np.loadtxt(HUBBLE, skiprows=3, usecols=(9, 21, 22))
    wcs = WCS(fits.open(FRAME)[0].header)
    col, row = wcs.all_world2pix(cat[:, 1], cat[:, 2], 0)
    locs = np.stack([row + 0.5, col + 0.5], -1)  # pixel centers at +0.5
    mags = cat[:, 0]
    return locs, mags, mag_to_nmgy(mags)


def load_old_params():
    with open(OLD_PARAMS, "rb") as f:
        return pickle.load(f)


def load_params(name="params_broken"):
    """Model parameters: "params_broken" (two-segment power-law flux prior,
    the default) or "params" (single power law), both from fit_prior.py."""
    with open(os.path.join(DATA, f"{name}.pkl"), "rb") as f:
        return pickle.load(f)


def target_rect(pad=0):
    """(r0, r1, c0, c1) of the target in frame coordinates, dilated by pad."""
    r0, c0 = TARGET_ORIGIN
    h, w = TARGET_SHAPE
    return r0 - pad, r0 + h + pad, c0 - pad, c0 + w + pad


def to_target(locs):
    """Frame coordinates -> target coordinates (numpy or torch)."""
    return locs - np.array(TARGET_ORIGIN, dtype=np.float64)


def as_tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def make_pixel_model(params):
    from smcdet.tempered import PixelModel, TabulatedPixelModel

    if "psf_table" in params:  # the model of the misspecification study
        return TabulatedPixelModel(
            background=params["background"],
            adu_per_nmgy=params["adu_per_nmgy"],
            psf_table=params["psf_table"],
            psf_radius=params["psf_radius"],
            gain=params["gain"],
            dark_variance=params["dark_variance"],
            noise_c=params["noise_c"],
        )
    return PixelModel(
        background=params["background"],
        adu_per_nmgy=params["adu_per_nmgy"],
        psf_params=params["psf_params"],
        psf_radius=params["psf_radius"],
        noise_additive=params["noise_additive"],
        noise_multiplicative=params["noise_multiplicative"],
    )


def render_catalog(pm, locs, fluxes, shape, chunk=2048):
    """Expected image (ADU, background included) of a catalog.

    Args:
        pm: PixelModel; locs [n, 2] and fluxes [n] in the image's coordinates
        shape: (h, w) of the image

    Each star is rendered into its (2R+1)^2 PSF patch around floor(loc)
    (the support of PixelModel.contribution) and added into the image.
    """
    h, w = shape
    R = pm.psf_radius
    P = 2 * R + 1
    locs = torch.as_tensor(locs, dtype=torch.float32)
    fluxes = torch.as_tensor(fluxes, dtype=torch.float32)
    out = torch.full((h + 2 * P, w + 2 * P), float(pm.background))
    for s in range(0, len(locs), chunk):
        lc, fl = locs[s : s + chunk], fluxes[s : s + chunk]
        origin = lc.floor() - R  # [n, 2] patch corner, image coordinates
        patch = pm.contribution(lc[:, None], fl[:, None], origin, P, P)[:, 0]
        for k in range(len(lc)):
            a, b = int(origin[k, 0]) + P, int(origin[k, 1]) + P
            if -P < a - P < h and -P < b - P < w:
                out[a : a + P, b : b + P] += patch[k]
    return out[P : P + h, P : P + w]
