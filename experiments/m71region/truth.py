"""The Hubble catalog as truth for the SDSS r-band image.

The catalog's ground-system magnitude is Johnson V; the image is SDSS r. The
conversion r = V + a + b (V - I) is measured on the image itself, outside the
target (misspec_step1.py -> data/colour_law.json). It is empirical: the
intercept also absorbs the frame's zero point and the PSF's normalisation,
so it is the right conversion for this image and model, not a physical one.

Two versions bracket what is not known about faint red stars, where the law
cannot be checked star by star:
  "law"     colour clipped to the range the law was measured on
  "capped"  colour also capped at V - I = cap (1.7), i.e. no further
            brightening for the reddest stars

`sd` is the standard deviation (mag) of a star's true r about the converted
value: the scatter of the conversion (an upper bound, from bright stars) and
the catalog's own errors propagated through it.
"""

import json
import os

import numpy as np
from scipy import ndimage

import photometry as ph
import sdss

HERE = os.path.dirname(os.path.abspath(__file__))
VERSIONS = ("law", "capped")


def law():
    with open(os.path.join(HERE, "data", "colour_law.json")) as f:
        return json.load(f)


def r_mag(V, VI, version="law", L=None):
    L = law() if L is None else L
    hi = L["cap"] if version == "capped" else L["colour_range"][1]
    if version not in VERSIONS:
        raise ValueError(version)
    return V + L["intercept"] + L["slope"] * np.clip(VI, L["colour_range"][0], hi)


def catalog(version="law", L=None):
    """dict: locs [n, 2] (frame), V, VI, r, flux (nanomaggies, SDSS r), sd
    (mag), for the catalog stars with a measured V and I."""
    L = law() if L is None else L
    c = ph.hubble_full()
    ok = (c["V"] < 99) & (c["I"] < 99)
    V, VI = c["V"][ok], c["VI"][ok]
    r = r_mag(V, VI, version, L)
    b = L["slope"]
    sd = np.sqrt(L["intrinsic_sd"] ** 2 + ((1 + b) * c["Verr"][ok]) ** 2 + (b * c["Ierr"][ok]) ** 2)  # fmt: skip
    return dict(
        locs=c["locs"][ok], V=V, VI=VI, r=r, flux=10 ** ((22.5 - r) / 2.5), sd=sd
    )


def perturbed(flux, sd, rng):
    """Fluxes with the conversion's error added (for coverage benchmarks)."""
    return flux * 10 ** (-0.4 * sd * rng.standard_normal(len(flux)))


def saturated_stars():
    """Centres [m, 2] (frame) of the connected regions of the pipeline's
    SATUR mask: the saturated stars, from SDSS alone (the Hubble catalog
    lacks some of them)."""
    sat = sdss.load_fpm("SATUR")
    lab, n = ndimage.label(sat)
    return np.array(ndimage.center_of_mass(sat, lab, range(1, n + 1))) + 0.5
