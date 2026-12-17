#!/usr/bin/env python
"""Trial: the density level and the background level of a region, fitted on
its neighbourhood (fit_prior.py and fit_pixel_model.py fit one of each for
the whole field).

    fit_local.py check [--size 112 64]     (from the cluster's folder)

Everything else (PSF, noise, colour law, the flux law's shape) stays as
fitted. Both rules use only pixels and stars outside the region and
regions.GAP pixels around it, and never the target or its gap.

Density level. The field-wide fit gives the density at the region's
distances from the cluster centre (fit_prior.matched_weights; one bin for a
cluster without PRIOR_CENTRE). The neighbourhood, the fit region within D
pixels of the region's rectangle, gives the same quantity over the distance
bins it covers. The rule is

    density = field-wide density x (neighbourhood / field-wide, covered bins).

Background level. With the sampler's preparation (regions_data.new_prep) and
the catalog's stars brighter than the detection limit rendered in the
sampler's PSF patch, the light left over is

    image - (sky + offset) - tails - saturated stars - patch light.

Stars fainter than the limit are not rendered, so their light is part of
what is left over, and it grows with the star density. The rule is

    background = sky + offset + slope x density,

with the density of the rule above and the slope fitted over the field: the
median leftover of 64 x 64 squares against their density, through the
origin. (The neighbourhood's own leftover is a worse predictor where the
density changes across it; `check` scores both.)

A cluster whose slope is indistinguishable from zero sets it to zero in its
definition (FAINT_LIGHT_SLOPE in field.py; M71), and its background is then
unchanged.

    fit_local.py values NAME ... [--reach 60]
    fit_local.py build NAME ... [--reach 60] [--psf-radius R]
    fit_local.py official                  the parameter file of the reported runs

`values` prints the trial values for development regions. `build` writes the
dataset local_real_NAME (local_real_NAME_R<R> with --psf-radius): the
region's prepared image with the two values in its params_override, for
run_sampler.py. `check` scores the rules on
stand-in squares of the fit region, where the catalog and the image give the
answer, for several D. Nothing is written to the parameter files.
"""

import argparse
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared import common  # noqa: E402
from messier_shared import fit_prior as fp  # noqa: E402
from messier_shared import regions as rg  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402
from messier_shared import truth  # noqa: E402

DISTANCES = (60, 100, 150)  # candidate neighbourhood sizes D, pixels
MIN_BIN = 200  # fit-region pixels a distance bin needs to count as covered


def _near(shape, rect, reach):
    """Pixels within `reach` (Chebyshev) of a rectangle."""
    r0, r1, c0, c1 = rect
    out = np.zeros(shape, bool)
    out[max(r0 - reach, 0) : r1 + reach, max(c0 - reach, 0) : c1 + reach] = True
    return out


class Field:
    """The cluster's fit region and the catalog stars the prior counts."""

    def __init__(self):
        locs_h, mags_h, _ = common.hubble_catalog()
        self.shape = common.frame_shape()
        self.mask = fp.fit_region_mask(locs_h, mags_h, self.shape) & ~rg.forbidden()
        self.centre = getattr(cluster.field(), "PRIOR_CENTRE", None)
        lower = float(common.mag_to_nmgy(common.DETECTION_MAG))
        upper = float(common.mag_to_nmgy(fp.UPPER_MAG))
        c = truth.catalog("law")
        keep = (c["flux"] >= lower) & (c["flux"] <= upper)
        self.locs = c["locs"][keep]
        self.lower = lower
        rr, cc = np.mgrid[0 : self.shape[0], 0 : self.shape[1]]
        if self.centre is None:
            self.rad = np.zeros(self.shape)
            self.star_rad = np.zeros(len(self.locs))
        else:
            self.rad = np.hypot(rr + 0.5 - self.centre[0], cc + 0.5 - self.centre[1])
            self.star_rad = np.hypot(*(self.locs - np.array(self.centre)).T)
        i, j = np.floor(self.locs).astype(int).T
        self.on = (i >= 0) & (i < self.shape[0]) & (j >= 0) & (j < self.shape[1])
        self.pix = (i.clip(0, self.shape[0] - 1), j.clip(0, self.shape[1] - 1))

    def edges(self, rect, bins=fp.PRIOR_BINS):
        """Distance bins holding equal numbers of the region's pixels."""
        if self.centre is None:
            return np.array([-1.0, 1.0])
        r0, r1, c0, c1 = rect
        e = np.quantile(self.rad[r0:r1, c0:c1].ravel(), np.linspace(0, 1, bins + 1))
        e[0], e[-1] = e[0] - 1e-9, e[-1] + 1e-9
        return e

    def by_bin(self, mask, edges):
        """(fit pixels, stars) of a pixel mask in each distance bin."""
        px = np.histogram(self.rad[mask], edges)[0].astype(float)
        s = self.on & mask[self.pix]
        return px, np.histogram(self.star_rad[s], edges)[0].astype(float)

    def density(self, rect, reach):
        """The rule's density for a region, with its parts."""
        e = self.edges(rect)
        away = self.mask & ~_near(self.shape, rect, rg.GAP)
        px_f, n_f = self.by_bin(away, e)
        px_l, n_l = self.by_bin(away & _near(self.shape, rect, reach), e)
        if (px_f < MIN_BIN).any():
            raise ValueError("a distance bin of the region has too little fit region")
        cov = px_l >= MIN_BIN
        if not cov.any():
            raise ValueError("the neighbourhood covers none of the region's distances")
        field = float(np.mean(n_f / px_f))
        ratio = float(np.mean(n_l[cov] / px_l[cov]) / np.mean(n_f[cov] / px_f[cov]))
        return dict(
            field=field,
            ratio=ratio,
            density=field * ratio,
            covered=int(cov.sum()),
            bins=len(cov),
            stars=float(n_l[cov].sum()),
        )

    def own_density(self, rect):
        """The catalog's density inside a region (the answer, for a stand-in)."""
        inside = self.mask & _near(self.shape, rect, 0)
        s = self.on & inside[self.pix]
        return float(s.sum() / inside.sum()), int(s.sum())


class Leftover:
    """The light the model leaves over, on the usable pixels of the frame."""

    def __init__(self):
        model = rd.pixel_model()
        params = common.load_params(cluster.named("PRIOR_PARAMS"))
        radius = rd.patch_radius() or model["psf_radius"]
        self.use = rg.outside()
        rows, cols = np.nonzero(self.use)
        self.box = (rows.min(), rows.max() + 1, cols.min(), cols.max() + 1)
        r0, r1, c0, c1 = self.box
        image, sky, sat, bad = rd.frame_padded(self.box, model, params)
        sl, sf = rd.saturated_table(model)
        origin = np.array([r0 - rd.PAD, c0 - rd.PAD], dtype=np.float64)
        valid, fixed, level, _ = rd.new_prep(image, sky, sat, bad, model, sl - origin, sf, radius=radius, row0=origin[0])  # fmt: skip
        inner = (slice(rd.PAD, -rd.PAD), slice(rd.PAD, -rd.PAD))
        c = truth.catalog("law")
        keep = c["flux"] >= float(params["flux_lower"])
        if len(sl):
            from scipy import spatial

            keep &= spatial.cKDTree(sl).query(c["locs"])[0] > 1e-6
        loc = c["locs"][keep] - np.array([r0, c0], dtype=np.float64)
        H, W = r1 - r0, c1 - c0
        near = ((loc > -radius - 1) & (loc < np.array([H, W]) + radius + 1)).all(1)
        pm = common.make_pixel_model(
            {
                **params,
                "psf_radius": radius,
                "background": 0.0,
                **rd.row_offset(model, r0),
            }  # fmt: skip
        )
        patch = common.render_catalog(pm, loc[near], c["flux"][keep][near], (H, W))
        self.patch = np.asarray(patch, dtype=np.float64)
        self.left = image[inner] - level - fixed - self.patch
        self.ok = valid & self.use[r0:r1, c0:c1]
        self.offset = float(model["background_offset"])

    def crop(self, mask):
        r0, r1, c0, c1 = self.box
        return mask[r0:r1, c0:c1] & self.ok

    def level(self, pixels):
        """Estimates of the leftover level on a set of pixels: its mean, its
        mean over the half of the pixels with the least star light, its
        median; and the number of pixels."""
        v, p = self.left[pixels], self.patch[pixels]
        if len(v) < 500:
            raise ValueError("too few pixels")
        faint = p <= np.median(p)
        return dict(mean=float(v.mean()), low=float(v[faint].mean()), median=float(np.median(v)), n=len(v))  # fmt: skip

    def background(self, rect, reach):
        shape = self.use.shape
        ring = _near(shape, rect, reach) & ~_near(shape, rect, rg.GAP)
        return self.level(self.crop(ring))

    def own(self, rect):
        return self.level(self.crop(_near(self.use.shape, rect, 0)))


def stand_ins(mask, size, share=0.8, step=8):
    """Non-overlapping size x size squares at least `share` on a pixel mask,
    the fullest first (greedy, corners on a grid of `step` pixels)."""
    R, C = mask.shape
    total = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    A, B = np.meshgrid(np.arange(0, R - size + 1, step), np.arange(0, C - size + 1, step), indexing="ij")  # fmt: skip
    full = (total[A + size, B + size] - total[A, B + size] - total[A + size, B] + total[A, B]) / size**2  # fmt: skip
    out = []
    for i in np.argsort(-full, axis=None, kind="stable"):
        if full.flat[i] < share:
            break
        a, b = int(A.flat[i]), int(B.flat[i])
        if all(abs(a - r[0]) >= size or abs(b - r[2]) >= size for r in out):
            out.append((a, a + size, b, b + size))
    return out


def _errors(name, e, scale=1.0, unit="", note=""):
    e = scale * np.asarray(e)
    print(f"  {name:24s} mean error {e.mean():+6.2f}{unit}   rms {np.sqrt((e**2).mean()):5.2f}{unit}   worst {np.abs(e).max():5.2f}{unit}   {note}")  # fmt: skip


def check_density(field, size):
    rows = []
    for rect in stand_ins(field.mask, size):
        try:
            rows.append((field.own_density(rect), [field.density(rect, D) for D in DISTANCES]))  # fmt: skip
        except ValueError:
            continue
    true = np.array([r[0][0] for r in rows])
    noise = np.sqrt(np.mean(1 / np.array([r[0][1] for r in rows])))
    print(f"\ndensity, {len(rows)} stand-in squares of {size} x {size} (stars per pixel above the limit; errors in percent; counting noise alone is {100 * noise:.1f}% rms)")  # fmt: skip
    _errors("field-wide (current)", np.log(np.array([r[1][0]["field"] for r in rows]) / true), 100, "%")  # fmt: skip
    for k, D in enumerate(DISTANCES):
        d = [r[1][k] for r in rows]
        note = f"distance bins covered {np.mean([x['covered'] for x in d]):.1f} of {d[0]['bins']}; neighbourhood stars {np.mean([x['stars'] for x in d]):.0f}"  # fmt: skip
        _errors(f"local rule, D = {D}", np.log(np.array([x["density"] for x in d]) / true), 100, "%", note)  # fmt: skip
    return rows


def slope(field, left, reach, size=64, share=0.7):
    """The light left over per unit of star density, fitted over the field:
    least squares through the origin of the squares' median leftover on the
    density the rule gives them. Returns (slope, squares' rows)."""
    rows = []
    for rect in stand_ins(left.use & field.mask, size, share):
        try:
            rows.append((left.own(rect)["median"], field.density(rect, reach)["density"], left.background(rect, reach)["median"], rect))  # fmt: skip
        except ValueError:
            continue
    own, dens = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    return float(own @ dens / (dens @ dens)), rows


def check_background(field, left, size):
    """Three predictions of a square's median leftover: none (current), the
    neighbourhood's median, and slope x the rule's density, the slope fitted
    on the other squares."""
    for D in DISTANCES:
        k, rows = slope(field, left, D, size)
        own, dens, ring = (np.array([r[i] for r in rows]) for i in range(3))
        n = len(rows)
        if D == DISTANCES[0]:
            print(f"\nbackground, {n} stand-in squares of {size} x {size} (median light left over, counts per pixel: {own.mean():+.2f} on average, sd {own.std():.2f} between squares; correlation with the rule's density {np.corrcoef(own, dens)[0, 1]:.2f})")  # fmt: skip
            _errors("field-wide (current)", -own)
        _errors(f"neighbourhood, D = {D}", ring - own)
        loo = [dens[i] * (np.delete(own, i) @ np.delete(dens, i)) / (np.delete(dens, i) @ np.delete(dens, i)) - own[i] for i in range(n)]  # fmt: skip
        _errors(f"slope x density, D = {D}", loo, note=f"slope {k:.1f} counts per star per pixel")  # fmt: skip


def check(sizes):
    torch.set_num_threads(8)
    field, left = Field(), Leftover()
    for size in sizes:
        check_density(field, size)
        check_background(field, left, size)


def values(names, reach):
    """Trial values for named development regions (never the target)."""
    torch.set_num_threads(8)
    field, left = Field(), Leftover()
    k, rows = slope(field, left, reach)
    print(
        f"D = {reach}; slope {k:.2f} counts per star per pixel, from {len(rows)} squares"
    )
    if fixed_slope() is not None:
        k = fixed_slope()
        print(f"the cluster's definition fixes the slope at {k:.2f}")
    for name in names:
        rect = rd.REGIONS[name]
        rd.check_rect(rect)
        d = field.density(rect, reach)
        print(f"{name} {rect}: density {d['density']:.4f} (field-wide {d['field']:.4f} x {d['ratio']:.3f}; {d['covered']} of {d['bins']} distance bins, {d['stars']:.0f} stars); background {left.offset:+.2f} {k * d['density']:+.2f} counts above the sky")  # fmt: skip


def fixed_slope():
    """The cluster's slope if its definition fixes it, else None."""
    return getattr(cluster.field(), "FAINT_LIGHT_SLOPE", None)


def build(names, reach, psf_radius=None):
    """Datasets of development regions (never the target) with the local
    density and background in their params_override."""
    torch.set_num_threads(8)
    field = Field()
    k = fixed_slope()
    if k is None:
        k, rows = slope(field, Leftover(), reach)
        print(f"slope {k:.2f} counts per star per pixel, from {len(rows)} squares")
    for region in names:
        rect = rd.REGIONS[region]
        rd.check_rect(rect)
        src = torch.load(os.path.join(rd.OUT, f"{cluster.named('DEV_PREFIX')}{region}.pt"), map_location="cpu", weights_only=False)  # fmt: skip
        name = f"local_real_{region}"
        if psf_radius is not None and psf_radius != src["psf_radius"]:
            name += f"_R{psf_radius}"
        d = field.density(rect, reach)
        old = common.load_params(src["params"])
        level = float(src["params_override"]["background"])
        # prepared again above the local background (regions_data.new_prep)
        out = rd.build_new(name, rect, params_name=src["params"], psf_radius=psf_radius or src["psf_radius"], background=level + k * d["density"])  # fmt: skip
        out["params_override"] = dict(out["params_override"], counts_rate=d["density"])
        out["local"] = dict(reach=reach, slope=k, **d)
        rd._save(out, name)
        print(f"{name}: density {old['counts_rate']:.4f} -> {d['density']:.4f} (field-wide {d['field']:.4f} x {d['ratio']:.3f}); background {level:.2f} -> {level + k * d['density']:.2f}; PSF patch radius {out['psf_radius']}")  # fmt: skip


def official(reach):
    """The parameter file of the reported runs (study.PARAMS): params_r with
    the target's local density and, as background, the target's sky level plus
    slope x density (params_r: the cluster's PRIOR_PARAMS). Uses stars and pixels outside the target and its gap, and
    the pipeline's sky level inside it. Refuses to overwrite."""
    torch.set_num_threads(8)
    name = cluster.field().PARAMS
    path = cluster.data(f"{name}.pkl")
    if os.path.exists(path):
        raise SystemExit(f"{path} exists; not overwriting")
    field = Field()
    assert not (field.mask & rg.forbidden()).any()
    k = fixed_slope()
    if k is None:
        left = Leftover()
        assert not (left.use & rg.forbidden()).any()
        k, rows = slope(field, left, reach)
        print(f"slope {k:.2f} counts per star per pixel, from {len(rows)} squares")
    old = common.load_params(cluster.named("PRIOR_PARAMS"))
    d = field.density(tuple(int(x) for x in rg.TEST), reach)
    src = torch.load(os.path.join(rd.OUT, cluster.named("TARGET_PREPARED") + ".pt"), map_location="cpu", weights_only=False)  # fmt: skip
    level = float(src["params_override"]["background"])
    new = dict(old, counts_rate=float(d["density"]), background=level + k * float(d["density"]))  # fmt: skip
    with open(path, "wb") as f:
        pickle.dump(new, f)
    print(f"{name}: density {old['counts_rate']:.5f} -> {new['counts_rate']:.5f}; background {level:.3f} -> {new['background']:.3f} (slope {k:.2f})")  # fmt: skip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["check", "values", "build", "official"])
    ap.add_argument("regions", nargs="*", help="values, build: development regions")
    ap.add_argument("--size", type=int, nargs="+", default=[112, 64])
    ap.add_argument("--reach", type=int, default=DISTANCES[0])
    ap.add_argument("--psf-radius", type=int, help="build: the sampler's patch radius")
    args = ap.parse_args()
    if args.command == "check":
        check(args.size)
    elif args.command == "values":
        values(args.regions, args.reach)
    elif args.command == "official":
        official(args.reach)
    else:
        build(args.regions, args.reach, args.psf_radius)


if __name__ == "__main__":
    main()
