"""Data partition of a cluster's frame (for M71, decided 2026-12-09 for the
model-misspecification study). The rectangles are in the cluster's field.py.

All coordinates are frame (row, col), as in common.py.

  TEST     the target (320 x 160 for M71). Frozen: nothing is fitted, tuned or
           inspected on it until the single confirmation run at the end of the study.
           The two existing runs on it (C4_fw, both priors) are the baseline.
  GAP      20 pixels around the target that no analysis uses either, so that
           light from stars the analysis fits cannot leak information about
           target pixels beyond what the catalog already gives.
  OUTSIDE  every on-frame pixel at least EDGE pixels inside the Hubble
           footprint and outside target + gap. Diagnostics and model fitting
           use these pixels only. A cluster's field.py may set a wider EDGE,
           and FIT_EXCLUDE = (row, col, radius) to leave out a disc (a core
           too crowded to fit).
  blocks   OUTSIDE is cut into 64 x 64 blocks in a checkerboard: "fit" blocks
           estimate parameters, "validate" blocks check them. Blocks, not
           pixels, are also the resampling unit for standard errors, because
           residuals near a star are correlated.
  DEV_*    two windows for sampler runs during development: a denser one
           (toward the cluster centre) and a sparser one, bracketing the
           target's source density.
"""

import numpy as np
from matplotlib.path import Path
from scipy import ndimage
from scipy.spatial import ConvexHull

from messier_shared import cluster
from messier_shared.common import frame_shape, hubble_catalog

GAP = 20
EDGE = 16  # distance kept from the edge of Hubble coverage
BLOCK = 64
# Pixels no fit and no sampler run uses: those within SAT_MASK steps (along
# rows or columns, so a diamond) of a pixel the pipeline flags as saturated,
# and those within BAD_GROW steps of an interpolated or cosmic-ray pixel. A
# cluster's field.py may set its own SAT_MASK.
SAT_MASK = 10
BAD_GROW = 2


def __getattr__(name):
    """TEST, DEV_DENSE, DEV_SPARSE: the cluster's rectangles (its field.py)."""
    if name == "TEST":
        return cluster.target()
    if name in ("DEV_DENSE", "DEV_SPARSE"):
        return tuple(cluster.field().DEV[name[4:].lower()])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def sat_mask():
    """Steps by which the saturated pixels are grown (the cluster's SAT_MASK)."""
    return getattr(cluster.field(), "SAT_MASK", SAT_MASK)


def masked(sat, bad):
    """Boolean, the shape of the flags: the masked pixels, given the
    pipeline's SATUR and INTERP | CR flags. The one definition used by the
    model fits (fit_common.py) and by the sampler's preparation
    (regions_data.py)."""
    return ndimage.binary_dilation(sat, iterations=sat_mask()) | ndimage.binary_dilation(bad, iterations=BAD_GROW)  # fmt: skip


def corrupt(sat, bad):
    """Boolean: the pixels whose counts are not the sky's light, the flagged
    ones grown by BAD_GROW steps. The rest of the masked pixels (the margin
    around saturated pixels) are left out of the likelihood because the
    model fits them poorly, but their counts are light."""
    return ndimage.binary_dilation(sat | bad, iterations=BAD_GROW)


def footprint():
    """Boolean [R, C]: on-frame pixels inside the convex hull of the Hubble
    catalog."""
    locs, _, _ = hubble_catalog()
    R, C = frame_shape()
    hull = ConvexHull(locs)
    path = Path(locs[hull.vertices])
    rr, cc = np.mgrid[0:R, 0:C]
    pts = np.stack([rr.ravel() + 0.5, cc.ravel() + 0.5], -1)
    return path.contains_points(pts).reshape(R, C)


def forbidden():
    """Boolean [R, C]: the target and its gap."""
    R, C = frame_shape()
    out = np.zeros((R, C), bool)
    r0, r1, c0, c1 = cluster.target()
    out[r0 - GAP : r1 + GAP, c0 - GAP : c1 + GAP] = True
    return out


def outside():
    """Boolean [R, C]: the pixels diagnostics and fitting may use."""
    f = cluster.field()
    inside = ndimage.binary_erosion(
        footprint(),
        structure=np.ones((3, 3), bool),
        iterations=getattr(f, "EDGE", EDGE),
    )
    out = inside & ~forbidden()
    disc = getattr(f, "FIT_EXCLUDE", None)
    if disc is not None:
        R, C = out.shape
        rr, cc = np.mgrid[0:R, 0:C]
        out &= np.hypot(rr + 0.5 - disc[0], cc + 0.5 - disc[1]) >= disc[2]
    return out


def block_ids():
    """Integer [R, C] block index, and whether each pixel is in a "fit" block."""
    R, C = frame_shape()
    rr, cc = np.mgrid[0:R, 0:C]
    br, bc = rr // BLOCK, cc // BLOCK
    return br * (C // BLOCK + 1) + bc, (br + bc) % 2 == 0


def check_allowed(mask):
    """Raise if a pixel mask touches the target or its gap."""
    if (mask & forbidden()).any():
        raise ValueError("analysis pixels overlap the frozen target region")
