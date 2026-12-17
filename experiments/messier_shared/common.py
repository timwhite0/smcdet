"""Shared setup for cataloging a region of a cluster's SDSS frame.

Coordinates: (row, col) pixel coordinates of the cluster's SDSS frame (r
band), with (0, 0) the corner of the first pixel, so pixel (i, j) covers
[i, i+1) x [j, j+1). The target region is the rectangle TARGET of the
cluster's field.py.

The names that depend on the cluster (HERE, DATA, HUBBLE, FRAME,
TARGET_ORIGIN, TARGET_SHAPE, DETECTION_MAG, and the legacy files OLD_PARAMS
and TARGET_IMAGE) are looked up when used (see cluster.py).
"""

import pickle

import numpy as np
import torch
from astropy.io import fits
from astropy.wcs import WCS

from messier_shared import cluster

LATENT_PAD = 4  # latent ring around the target (sources outside can light it)
SATURATION_MAG = 14.0  # SDSS r-band saturation; brighter stars are masked


def _lookup(name):
    """The cluster-dependent names of this module."""
    if name == "HERE":  # the cluster's folder
        return cluster.root()
    if name == "DATA":
        return cluster.data()
    if name == "HUBBLE":  # the downloaded Hubble catalog
        return cluster.hubble_file()
    if name == "FRAME":  # the downloaded SDSS frame
        return cluster.sdss_files()["frame"]
    if name == "OLD_PARAMS":  # files of the first M71 experiments (data/legacy)
        return cluster.data("legacy", "params.pkl")
    if name == "TARGET_IMAGE":
        return cluster.data("legacy", "full_image.pt")
    if name == "TARGET_ORIGIN":  # (row, col) of the target's corner in the frame
        r0, r1, c0, c1 = cluster.target()
        return (r0, c0)
    if name == "TARGET_SHAPE":
        r0, r1, c0, c1 = cluster.target()
        return (r1 - r0, c1 - c0)
    if name == "DETECTION_MAG":  # brighter stars are the objects of inference
        return cluster.field().DETECTION_MAG
    raise AttributeError(name)


def __getattr__(name):
    try:
        return _lookup(name)
    except AttributeError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def mag_to_nmgy(mag):
    return 10 ** ((22.5 - np.asarray(mag, dtype=np.float64)) / 2.5)


def frame_shape():
    h = fits.open(_lookup("FRAME"))[0].header
    return int(h["NAXIS2"]), int(h["NAXIS1"])  # (rows, cols)


def hubble_catalog():
    """All Hubble stars in frame coordinates.

    Returns:
        locs [n, 2] float64 (row, col), mags [n], fluxes [n] (nmgy), as numpy
    """
    cat = np.loadtxt(_lookup("HUBBLE"), skiprows=3, usecols=(9, 21, 22))
    wcs = WCS(fits.open(_lookup("FRAME"))[0].header)
    col, row = wcs.all_world2pix(cat[:, 1], cat[:, 2], 0)
    locs = np.stack([row + 0.5, col + 0.5], -1)  # pixel centers at +0.5
    mags = cat[:, 0]
    return locs, mags, mag_to_nmgy(mags)


def load_old_params():
    with open(_lookup("OLD_PARAMS"), "rb") as f:
        return pickle.load(f)


def load_params(name="params_broken"):
    """Model parameters: "params_broken" (two-segment power-law flux prior,
    the default) or "params" (single power law), both from M71's first prior
    fit; "params_r" is the fitted model of fit_prior.py."""
    with open(cluster.data(f"{name}.pkl"), "rb") as f:
        return pickle.load(f)


def target_rect(pad=0):
    """(r0, r1, c0, c1) of the target in frame coordinates, dilated by pad."""
    r0, c0 = _lookup("TARGET_ORIGIN")
    h, w = _lookup("TARGET_SHAPE")
    return r0 - pad, r0 + h + pad, c0 - pad, c0 + w + pad


def to_target(locs):
    """Frame coordinates -> target coordinates (numpy or torch)."""
    return locs - np.array(_lookup("TARGET_ORIGIN"), dtype=np.float64)


def as_tensor(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def make_pixel_model(params):
    from smcdet.tempered import PixelModel, TabulatedPixelModel

    if "psf_table" in params:  # the model of the misspecification study
        if params.get("psf_row_tables") is not None and "psf_row_offset" not in params:
            raise ValueError("this PSF depends on the frame row: the image's psf_row_offset is needed (a dataset's params_override has it)")  # fmt: skip
        return TabulatedPixelModel(
            background=params["background"],
            adu_per_nmgy=params["adu_per_nmgy"],
            psf_table=params["psf_table"],
            psf_radius=params["psf_radius"],
            gain=params["gain"],
            dark_variance=params["dark_variance"],
            noise_c=params["noise_c"],
            # a PSF that depends on the frame row (fit_pixel_model.py), and
            # the frame row of the image's first row (set by the dataset)
            psf_row_tables=params.get("psf_row_tables"),
            psf_row_coef=params.get("psf_row_coef"),
            psf_row_range=params.get("psf_row_range"),
            psf_row_offset=params.get("psf_row_offset", 0.0),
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
