#!/usr/bin/env python
"""The sampler's fitted PSF against the SDSS pipeline's (psField) PSF at the
two development regions.

    psf_compare.py

The pipeline's PSF model can vary with position on the frame, but for this
field and band its file has no variation (nrow_b = ncol_b = 1; it records no
PSF stars in r, psf_nstar = 0, status 3), so it is one image, like the fitted
one. Both are shown for a star at the centre of a pixel. For the
differences, the fitted PSF is first given the best amplitude and sub-pixel
shift against the other image on the central 11 x 11 pixels (as the isolated
stars are in gap_study.py psf), so that only differences of shape remain; they
are shown as a fraction of the local light. The last panel is the measured
quantity: the mean residual of isolated real stars about the fitted PSF.

Writes results/figures/gap/psf_compare.png and prints summary numbers.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402

cluster.use(os.path.dirname(os.path.abspath(__file__)))  # an M71 script
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import gap_study as gs  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402
from messier_shared import sdss  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
HALF = 5
INK, GREY = "#191919", "#666666"


def fitted(pm, shift=(0.0, 0.0), half=16):
    n = 2 * half + 1
    loc = torch.tensor(
        [[half + 0.5 + shift[0], half + 0.5 + shift[1]]], dtype=torch.float32
    )
    return pm.contribution_flat(loc, torch.ones(1), torch.zeros(1, 2), n, n)[0].double().numpy() / pm.adu_per_nmgy  # fmt: skip


def shape_difference(pm, other):
    """(other - a * fitted(shift)) / (a * fitted(shift)) on the central
    11 x 11 pixels, with a and shift fitted by least squares weighted by
    1 / light (photon-noise weights); also the fit."""
    c = other.shape[0] // 2
    sl = (slice(c - HALF, c + HALF + 1),) * 2
    y = other[sl]
    a, sh = y.sum() / fitted(pm)[16 - HALF : 16 + HALF + 1, 16 - HALF : 16 + HALF + 1].sum(), np.zeros(2)  # fmt: skip
    cut = lambda s: fitted(pm, s)[16 - HALF : 16 + HALF + 1, 16 - HALF : 16 + HALF + 1]  # noqa: E731
    for _ in range(6):
        P0 = cut(sh)
        dr = (cut(sh + [0.02, 0]) - cut(sh - [0.02, 0])) / 0.04
        dc = (cut(sh + [0, 0.02]) - cut(sh - [0, 0.02])) / 0.04
        X = np.stack([P0, a * dr, a * dc], -1).reshape(-1, 3)
        w = 1.0 / np.maximum(y, 1e-6).ravel()
        step = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ ((y - a * P0).ravel() * w))
        a, sh = a + step[0], sh + step[1:]
    P0 = a * cut(sh)
    return (y - P0) / P0, a, sh, y, P0


def moments(img):
    """Gaussian-weighted second moments of the core: size (pixels) and the
    two ellipticity components."""
    n = img.shape[0]
    g = np.arange(n) - n // 2
    rr, cc = np.meshgrid(g, g, indexing="ij")
    w = img * np.exp(-(rr**2 + cc**2) / (2 * 2.0**2))
    w = w / w.sum()
    mr, mc = (w * rr).sum(), (w * cc).sum()
    qrr, qcc, qrc = (w * (rr - mr) ** 2).sum(), (w * (cc - mc) ** 2).sum(), (w * (rr - mr) * (cc - mc)).sum()  # fmt: skip
    return np.sqrt(qrr + qcc), (qrr - qcc) / (qrr + qcc), 2 * qrc / (qrr + qcc)


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    d = gs.dataset("new_real_dense")
    pm = gs.pixel_model(d)
    kl = sdss.KLPsf()
    centres = {reg: ((r0 + r1) / 2, (c0 + c1) / 2) for reg, (r0, r1, c0, c1) in rd.REGIONS.items()}  # fmt: skip
    K = {reg: kl.at(*centres[reg]) for reg in centres}
    K = {reg: v[25 - 16 : 25 + 17, 25 - 16 : 25 + 17] for reg, v in K.items()}
    F = fitted(pm)
    for name, img in (("fitted", F), ("SDSS at dense", K["dense"]), ("SDSS at sparse", K["sparse"])):  # fmt: skip
        s, e1, e2 = moments(img)
        print(f"{name:16s}: sum on 33 x 33 {img.sum():.4f}; peak / sum of central 11 x 11 {img.max() / img[11:22, 11:22].sum():.4f}; size {s:.3f} px, ellipticity (rows vs cols) {e1:+.4f}, (diagonal) {e2:+.4f}")  # fmt: skip
    D = {}
    for reg in K:
        eps, a, sh, y, P0 = shape_difference(pm, K[reg])
        rms = np.sqrt((eps**2 * P0**2).sum() / (P0**2).sum())
        D[reg] = eps
        print(f"SDSS at {reg} against fitted: amplitude {a:.4f}, shift ({sh[0]:+.3f}, {sh[1]:+.3f}) px, light-weighted rms difference of shape {rms:.4f}, largest |difference| within 3 px {np.abs(eps[2:9, 2:9]).max():.3f}")  # fmt: skip
    kk = (K["sparse"] / K["sparse"][11:22, 11:22].sum() - K["dense"] / K["dense"][11:22, 11:22].sum())[11:22, 11:22] / (K["dense"] / K["dense"][11:22, 11:22].sum())[11:22, 11:22]  # fmt: skip
    wgt = K["dense"][11:22, 11:22] ** 2
    print(f"SDSS at sparse against SDSS at dense: light-weighted rms difference {np.sqrt((kk**2 * wgt).sum() / wgt.sum()):.4f}")  # fmt: skip
    R = torch.load(os.path.join(gs.OUT, "psf.pt"), weights_only=False)["summary"]
    meas = {reg: R[f"real | {reg} | 14-19"]["mean_eps"].numpy() for reg in K}
    for reg in K:
        m = np.isfinite(meas[reg])
        w = (F[11:22, 11:22] ** 2)[m]
        r = np.sum(w * meas[reg][m] * D[reg][m]) / np.sqrt(np.sum(w * meas[reg][m] ** 2) * np.sum(w * D[reg][m] ** 2))  # fmt: skip
        print(f"{reg}: light-weighted correlation between the measured residual pattern and (SDSS - fitted): {r:+.3f}")  # fmt: skip

    same = np.array_equal(K["dense"], K["sparse"])
    print("SDSS PSF identical at the two regions:", same)
    fig, axes = plt.subplots(2, 4, figsize=(17, 8.2))
    ext = (-16.5, 16.5, 16.5, -16.5)
    norm = LogNorm(1e-5, 0.1)
    for ax, img, t in ((axes[0, 0], F, "fitted PSF"), (axes[0, 1], K["dense"], "SDSS pipeline PSF (the same over the frame)"), (axes[0, 2], K["dense"] / np.clip(F, 1e-7, None), "SDSS / fitted")):  # fmt: skip
        if t == "SDSS / fitted":
            im = ax.imshow(np.clip(img, 0.25, 4), cmap="RdBu_r", norm=LogNorm(0.25, 4), extent=ext)  # fmt: skip
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="ratio (clipped at 1/4 and 4)")  # fmt: skip
        else:
            im = ax.imshow(
                np.clip(img, 1e-5, None), cmap="Blues", norm=norm, extent=ext
            )
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="fraction of the star's light per pixel")  # fmt: skip
        ax.set_title(t, fontsize=10, color=INK)
    ax = axes[0, 3]
    g = np.arange(33) - 16
    rr = np.hypot(*np.meshgrid(g, g, indexing="ij"))
    for img, c, lab, ls in ((F, "#257de0", "fitted", "-"), (K["dense"], "#f47230", "SDSS pipeline", "-")):  # fmt: skip
        prof = [img[(rr >= k - 0.5) & (rr < k + 0.5)].mean() for k in range(17)]
        ax.plot(range(17), prof, color=c, lw=2, ls=ls, marker="o", ms=3, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("distance from the star (px)", fontsize=9, color=GREY)
    ax.set_ylabel("fraction of light per pixel", fontsize=9, color=GREY)
    ax.set_title("radial profiles", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e6e6e6", lw=0.6)
    e5 = (-HALF - 0.5, HALF + 0.5, HALF + 0.5, -HALF - 0.5)
    kw = dict(cmap="RdBu_r", vmin=-0.08, vmax=0.08, extent=e5)
    for ax, img, t in (
        (axes[1, 0], D["dense"], "(SDSS - fitted) / fitted"),
        (axes[1, 1], meas["dense"], "measured: (real dense stars - fitted) / fitted"),
        (axes[1, 2], meas["sparse"], "measured: (real sparse stars - fitted) / fitted"),
        (axes[1, 3], meas["sparse"] - meas["dense"], "measured: sparse minus dense"),
    ):
        wide = t.startswith("(SDSS")  # several times larger: its own scale
        im = ax.imshow(img, **(dict(kw, vmin=-0.3, vmax=0.3) if wide else kw))
        ax.set_title(t + (" (wider colour scale)" if wide else ""), fontsize=10, color=INK)  # fmt: skip
        fig.colorbar(
            im, ax=ax, fraction=0.046, pad=0.02, label="difference / local light"
        )
    for ax in axes.ravel():
        ax.tick_params(colors=GREY, labelsize=8)
    for ax in list(axes[0, :3]) + list(axes[1]):
        ax.set_xlabel("columns from the star", fontsize=9, color=GREY)
        ax.set_ylabel("rows from the star", fontsize=9, color=GREY)
    fig.suptitle("Fitted PSF against the SDSS pipeline's PSF. Top: the PSFs (log scale, 33 x 33 px). Bottom: differences of shape on the central 11 x 11 px after matching amplitude and position", fontsize=10.5, color=INK)  # fmt: skip
    fig.tight_layout()
    path = os.path.join(HERE, "results", "figures", "gap", "psf_compare.png")
    fig.savefig(path, dpi=140)
    print("wrote", path)


if __name__ == "__main__":
    main()
