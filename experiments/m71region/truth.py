"""The Hubble catalog as truth for the SDSS r-band image.

The catalog's ground-system magnitude is Johnson V; the image is SDSS r. The
conversion r = V + a + b (V - I) is measured on the image itself, outside the
target (misspec_step1.py, then misspec_final.py -> data/colour_law.json). It is empirical: the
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
    """The conversion under the chosen pixel model (misspec_final.py), or,
    before that exists, the one measured with the pipeline PSF in step 1."""
    for name in ("colour_law.json", "colour_law_step1.json"):
        path = os.path.join(HERE, "data", name)
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    raise FileNotFoundError("run misspec_step1.py first")


def r_mag(V, VI, version="law", L=None):
    L = law() if L is None else L
    hi = L["cap"] if version == "capped" else L["colour_range"][1]
    if version not in VERSIONS:
        raise ValueError(version)
    return V + L["intercept"] + L["slope"] * np.clip(VI, L["colour_range"][0], hi)


def _json(name):
    path = os.path.join(HERE, "data", name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)


def catalog(version="law", L=None, corrections=True):
    """dict: locs [n, 2] (frame), V, VI, r, flux (nanomaggies, SDSS r), sd
    (mag), for the catalog stars with a measured V and I.

    With corrections, the catalog errors found by misspec_step1.py outside the
    target are applied: bright entries with no light at their position are
    dropped, and bright sources the catalog lacks are added (with V and V - I
    set to nan, r as measured)."""
    L = law() if L is None else L
    c = ph.hubble_full()
    ok = (c["V"] < 99) & (c["I"] < 99)
    if corrections:
        for p in _json("phantoms.json"):
            ok &= np.hypot(*(c["locs"] - np.array(p["loc"])).T) > 0.01
    V, VI = c["V"][ok], c["VI"][ok]
    r = r_mag(V, VI, version, L)
    b = L["slope"]
    sd = np.sqrt(L["intrinsic_sd"] ** 2 + ((1 + b) * c["Verr"][ok]) ** 2 + (b * c["Ierr"][ok]) ** 2)  # fmt: skip
    locs = c["locs"][ok]
    if corrections:
        u = _json("uncatalogued.json")
        if u:
            # measured with the pipeline PSF: put on this conversion's flux scale
            shift = (
                L["intercept"]
                + L["slope"]
                - (L.get("step1_at_1", L["intercept"] + L["slope"]))
            )
            locs = np.concatenate([locs, np.array([e["loc"] for e in u])])
            r = np.concatenate([r, np.array([e["mag"] for e in u]) + shift])
            V, VI = np.concatenate([V, np.full(len(u), np.nan)]), np.concatenate([VI, np.full(len(u), np.nan)])  # fmt: skip
            sd = np.concatenate([sd, np.full(len(u), 0.05)])
    return dict(locs=locs, V=V, VI=VI, r=r, flux=10 ** ((22.5 - r) / 2.5), sd=sd)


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
