"""Data partition for the model-misspecification study (decided 2026-12-09).

All coordinates are frame (row, col), as in common.py.

  TEST     the 320 x 160 target. Frozen: nothing is fitted, tuned or inspected
           on it until the single confirmation run at the end of the study.
           The two existing runs on it (C4_fw, both priors) are the baseline.
  GAP      20 pixels around the target that no analysis uses either, so that
           light from stars the analysis fits cannot leak information about
           target pixels beyond what the catalog already gives.
  OUTSIDE  every on-frame pixel at least EDGE pixels inside the Hubble
           footprint and outside target + gap. Diagnostics and model fitting
           use these pixels only.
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

from common import TARGET_ORIGIN, TARGET_SHAPE, frame_shape, hubble_catalog

GAP = 20
EDGE = 16  # distance kept from the edge of Hubble coverage
BLOCK = 64

TEST = (TARGET_ORIGIN[0], TARGET_ORIGIN[0] + TARGET_SHAPE[0],
        TARGET_ORIGIN[1], TARGET_ORIGIN[1] + TARGET_SHAPE[1])  # fmt: skip
DEV_DENSE = (896, 1216, 1908, 2020)  # 320 x 112
DEV_SPARSE = (1240, 1320, 1744, 2016)  # 80 x 272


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
    r0, r1, c0, c1 = TEST
    out[r0 - GAP : r1 + GAP, c0 - GAP : c1 + GAP] = True
    return out


def outside():
    """Boolean [R, C]: the pixels diagnostics and fitting may use."""
    inside = ndimage.binary_erosion(
        footprint(), structure=np.ones((3, 3), bool), iterations=EDGE
    )
    return inside & ~forbidden()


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
