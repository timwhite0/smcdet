"""Raw SDSS inputs for the cluster's frame (r band): the image in counts, the
sky, the calibration, the instrument's noise parameters, the pipeline's pixel
masks (fpM) and its position-dependent PSF (psField).

Units. The frame file stores sky-subtracted, calibrated pixels in nanomaggies.
With calib[col] (nanomaggies per count) and sky[row, col] (counts),

    counts = nmgy / calib + sky,

and the pipeline's noise model for a pixel is

    Var(counts) = counts / gain + dark_variance.

"ADU" elsewhere in this project means these counts. Coordinates are (row, col)
with pixel (i, j) covering [i, i+1) x [j, j+1), as in common.py.
"""

import numpy as np
from astropy.io import fits
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

from messier_shared import cluster

BAND = 2  # r in (u, g, r, i, z)


def __getattr__(name):
    """FRAME, PSFIELD, FPM: the cluster's downloaded files (see cluster.py)."""
    if name in ("FRAME", "PSFIELD", "FPM"):
        return cluster.sdss_files()[name.lower()]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


FPM_PLANES = dict(INTERP=1, SATUR=2, NOTCHECKED=3, CR=10)  # HDU of each plane


def load_frame():
    """dict: nmgy [R, C], sky [R, C] (counts), calib [C] (nmgy per count),
    counts [R, C], gain (electrons per count), dark_variance (counts^2)."""
    with fits.open(cluster.sdss_files()["frame"]) as f:
        nmgy = f[0].data.astype(np.float64)
        calib = f[1].data.astype(np.float64)
        s = f[2].data
        small, sx, sy = s["ALLSKY"][0], s["XINTERP"][0], s["YINTERP"][0]
    # the sky as the project has always built it (experiments/deprecated/m71_checkerboard_v1/survey_utils):
    # nearest-neighbour lookup of the coarse sky image
    rows, cols = np.arange(small.shape[0]), np.arange(small.shape[1])
    interp = RegularGridInterpolator((rows, cols), small, method="nearest")
    yy = sy.clip(0, small.shape[0] - 1)
    xx = sx.clip(0, small.shape[1] - 1)
    pts = np.stack(np.meshgrid(yy, xx, indexing="ij"), -1)
    sky = interp(pts).astype(np.float64)
    with fits.open(cluster.sdss_files()["psfield"]) as p:
        gain = float(p[6].data["gain"][0][BAND])
        dark = float(p[6].data["dark_variance"][0][BAND])
    return dict(
        nmgy=nmgy,
        sky=sky,
        calib=calib,
        counts=nmgy / calib[None, :] + sky,
        gain=gain,
        dark_variance=dark,
    )


def load_fpm(plane, shape=(1489, 2048)):
    """Boolean [R, C] image of one fpM mask plane (e.g. "SATUR", "INTERP",
    "CR"), built from the plane's object masks (lists of row spans)."""
    out = np.zeros(shape, bool)
    with fits.open(cluster.sdss_files()["fpm"]) as f:
        t = f[FPM_PLANES[plane]].data
        if t is None:
            return out
        for rec in t:
            n = int(rec["nspan"])
            if n == 0:  # a rectangle with no span list
                out[rec["rmin"] : rec["rmax"] + 1, rec["cmin"] : rec["cmax"] + 1] = True
                continue
            # spans are stored as bytes: big-endian int16 triples (row, col1, col2)
            s = np.frombuffer(np.asarray(rec["s"], dtype=np.uint8).tobytes(), ">i2")
            s = s.reshape(-1, 3)[:n].astype(np.int64)
            r0, c0 = int(rec["row0"]), int(rec["col0"])
            for y, x1, x2 in s:
                if 0 <= y + r0 < shape[0]:  # a few spans run past the last row
                    out[y + r0, max(x1 + c0, 0) : x2 + c0 + 1] = True
            # every span must lie in the record's bounding box
            assert s[:, 0].min() >= rec["rmin"] and s[:, 0].max() <= rec["rmax"]
            assert s[:, 1].min() >= rec["cmin"] and s[:, 2].max() <= rec["cmax"]
    return out


class KLPsf:
    """The pipeline's PSF for this field and band: a position-dependent sum of
    eigenimages (51 x 51 pixels, centred on the middle pixel).

        psf(row, col) = sum_k [ sum_{i,j} c_k[j, i] (0.001 row)^i (0.001 col)^j ] E_k

    (the psField data model; i < nrow_b, j < ncol_b). at(row, col) returns the
    image for a star at the centre of a pixel near (row, col), normalized to
    unit sum; render() shifts it to the star's sub-pixel position.
    """

    SIZE = 51
    RADIUS = 25

    def __init__(self):
        with fits.open(cluster.sdss_files()["psfield"]) as p:
            t = p[BAND + 1].data
            self.nrow_b = int(t["nrow_b"][0])
            self.ncol_b = int(t["ncol_b"][0])
            self.c = np.asarray(t["c"], dtype=np.float64)  # [K, 5, 5]
            self.eig = np.stack(
                [
                    np.asarray(t["RROWS"][k], dtype=np.float64).reshape(
                        int(t["RNROW"][k]), int(t["RNCOL"][k])
                    )
                    for k in range(len(t))
                ]
            )
            h = p[6].data
            self.fit = {
                k: float(h[k][0][BAND])
                for k in (
                    "psf_sigma1",
                    "psf_sigma2",
                    "psf_b",
                    "psf_p0",
                    "psf_beta",
                    "psf_sigmap",
                    "psf_width",
                )
            }
        assert self.eig.shape[1:] == (self.SIZE, self.SIZE)

    def weights(self, row, col):
        w = np.zeros(len(self.eig))
        for i in range(self.nrow_b):
            for j in range(self.ncol_b):
                w += self.c[:, j, i] * (0.001 * row) ** i * (0.001 * col) ** j
        return w

    def at(self, row, col):
        img = np.tensordot(self.weights(row, col), self.eig, 1)
        return img / img.sum()

    def render(self, row, col):
        """(patch [51, 51], (r0, c0)): unit-flux image of a star at (row, col)
        and the frame coordinates of the patch's first pixel."""
        i, j = int(np.floor(row)), int(np.floor(col))
        dr, dc = row - i - 0.5, col - j - 0.5  # offset from the pixel centre
        img = ndimage.shift(self.at(row, col), (dr, dc), order=3, mode="constant")
        return img, (i - self.RADIUS, j - self.RADIUS)
