#!/usr/bin/env python
"""A real-image run scored by the rule of the earlier work on M2 (Portillo et
al. 2017, Feder et al. 2020, Liu et al. 2023, Regier 2025), for the table that
sets this sampler beside theirs.

    earlier_eval.py RUN --name NAME [--rect R0 R1 C0 C1]

The rule, fixed before the target was read:

  match      a detection and a reference star match if they are within 0.5
             pixels (Euclidean) and 0.5 magnitude
  reference  the Hubble catalog with its F606W magnitude taken as r, as in the
             earlier work; recall is over its stars brighter than the cut
             (22.065, the 1114 brightest of the earlier 100 x 100 region)

Correction after the target was scored (2026-12-14): the reference first used
the catalog's ground-system V (its column "Vground"), which is about 0.17
magnitude fainter than F606W here and gives 1014 stars brighter than the cut in
the earlier region. The catalog's F606W column ("Vvega") gives 1105, against
the 1114 the earlier work reports, so that is the column they used and the
primary reference now. The first version is kept as the variant "V ground".
  detections r magnitudes from the sampled fluxes; precision is over the
             detections brighter than the same cut (Regier 2025, section 6.2.3)
  region     reference stars and detections inside the rectangle (frame
             coordinates; default the cluster's EARLIER_REGION for its target,
             else the whole image); partners may lie outside it
  catalogs   each sampled catalog is scored and the scores averaged, as the
             earlier work did for PCAT's samples; F1 is per catalog

Where the papers are silent, the plainest reading is the primary one and the
others are printed beside it, each differing from the primary in one respect:

  one-to-one    no star or detection is used twice: recall is the largest
                one-to-one matching of the counted reference stars into all
                detections, over the counted stars; precision likewise for the
                counted detections into all reference stars
                (variant "any": a partner may be shared)
  masked        stars and detections on masked pixels are left out, as in all
                of this project's scoring (variant "masked in": kept)
  pool          partners need not pass the cut (variant "closed": one matching
                between counted detections and counted reference stars)
  V ground      variant: the catalog's ground-system V in place of F606W, for
                its stars with a measured I and with this project's catalog
                corrections (the reference of the first version)
  converted     variant: the reference magnitudes converted to r by the fitted
                colour relation (this project's own convention)
  cut 22.5      variant: the cut Liu et al. state for their reference

"#stars" is the number of detections brighter than the cut inside the region:
its mean and 5th and 95th percentiles over catalogs.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared import common  # noqa: E402
from messier_shared import score_runs as me  # noqa: E402

HERE = cluster.root()
OUT = os.path.join(HERE, "results", "analysis", "real")
CUT = 22.065
PRIMARY = dict(reference="f606w", one_to_one=True, drop_masked=True, pool="open", cut=CUT)  # fmt: skip
VARIANTS = {
    "primary": {},
    "V x 1.15": dict(reference="v115", cut=22.130),
    "V x 1.15 in": dict(reference="v115", cut=22.130, drop_masked=False),
    "V ground": dict(reference="vground"),
    "converted": dict(reference="converted"),
    "any": dict(one_to_one=False),
    "masked in": dict(drop_masked=False),
    "closed": dict(pool="closed"),
    "cut 22.5": dict(cut=22.5),
}


def pairs(dl, dm, rl, rm, radius=0.5, dmag=0.5):
    """Candidate matches [k, 2] (detection index, reference index)."""
    if len(dl) == 0 or len(rl) == 0:
        return np.zeros((0, 2), dtype=np.int64)
    p = cKDTree(dl).sparse_distance_matrix(cKDTree(rl), radius, output_type="ndarray")  # fmt: skip
    p = np.stack([p["i"], p["j"]], -1).astype(np.int64)
    return p[np.abs(dm[p[:, 0]] - rm[p[:, 1]]) <= dmag]


def matched(p, rows, n_rows, n_cols, one_to_one):
    """How many of `rows` (bool [n_rows], the first column of p) find a
    partner among the columns: any partner, or by a largest one-to-one
    matching of those rows into the columns."""
    p = p[rows[p[:, 0]]]
    if len(p) == 0:
        return 0
    if not one_to_one:
        return len(np.unique(p[:, 0]))
    g = csr_matrix((np.ones(len(p), dtype=np.int8), (p[:, 0], p[:, 1])), shape=(n_rows, n_cols))  # fmt: skip
    return int((maximum_bipartite_matching(g, perm_type="column") >= 0).sum())


def score_catalog(dl, dm, d_in, rl, rm, r_in, cut, one_to_one=True, pool="open"):
    """Precision, recall, F1 and the number of counted detections of one
    catalog. dl [n, 2], dm [n], d_in [n] (inside the region): detections;
    rl, rm, r_in: reference stars."""
    dc, rc = d_in & (dm < cut), r_in & (rm < cut)
    p = pairs(dl, dm, rl, rm)
    if pool == "closed":
        p = p[dc[p[:, 0]] & rc[p[:, 1]]]
        tp_d = tp_r = matched(p, dc, len(dl), len(rl), one_to_one)
        if not one_to_one:
            tp_r = matched(p[:, ::-1], rc, len(rl), len(dl), False)
    else:
        tp_d = matched(p, dc, len(dl), len(rl), one_to_one)
        tp_r = matched(p[:, ::-1], rc, len(rl), len(dl), one_to_one)
    prec = tp_d / max(dc.sum(), 1)
    rec = tp_r / max(rc.sum(), 1)
    f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    return prec, rec, f1, int(dc.sum())


def on_valid(locs, valid):
    """False for positions on masked pixels of the image; True outside it."""
    H, W = valid.shape
    i, j = np.floor(locs[:, 0]).astype(int), np.floor(locs[:, 1]).astype(int)
    ins = (i >= 0) & (i < H) & (j >= 0) & (j < W)
    ok = np.ones(len(locs), dtype=bool)
    ok[ins] = valid[i[ins], j[ins]]
    return ok


def inside(locs, rect):
    r0, r1, c0, c1 = rect
    return (locs[:, 0] >= r0) & (locs[:, 0] < r1) & (locs[:, 1] >= c0) & (locs[:, 1] < c1)  # fmt: skip


def local_rect(d, rect):
    """A frame rectangle in the dataset's coordinates (must lie in the image)."""
    r0, r1, c0, c1 = d["rect"]
    if rect is None:
        earlier = getattr(cluster.field(), "EARLIER_REGION", None)
        rect = earlier if earlier and tuple(d["rect"]) == tuple(cluster.target()) else d["rect"]  # fmt: skip
    a0, a1, b0, b1 = rect
    assert r0 <= a0 < a1 <= r1 and c0 <= b0 < b1 <= c1, (rect, d["rect"])
    return tuple(rect), (a0 - r0, a1 - r0, b0 - c0, b1 - c0)


F606W_COLUMN = 3  # "Vvega" of the Hubble catalog file


def f606w(d, margin=16, column=F606W_COLUMN, flux_factor=1.0):
    """Positions (dataset coordinates) and magnitudes (a column of the Hubble
    catalog file, its flux multiplied by flux_factor) of every star of the
    file within margin pixels of the dataset's image."""
    locs = common.hubble_catalog()[0]
    mag = np.loadtxt(common._lookup("HUBBLE"), skiprows=3, usecols=(column,))
    mag = mag - 2.5 * np.log10(flux_factor)
    r0, r1, c0, c1 = d["rect"]
    locs = locs - np.array([r0, c0], dtype=np.float64)
    k = (locs > -margin).all(1) & (locs[:, 0] < r1 - r0 + margin) & (locs[:, 1] < c1 - c0 + margin)  # fmt: skip
    return locs[k], mag[k]


def evaluate(o, d, rect, reference="f606w", one_to_one=True, drop_masked=True, pool="open", cut=CUT):  # fmt: skip
    if reference == "f606w":
        rl, rm = f606w(d)
    elif reference == "v115":
        # the BLISS notebook (case_studies/spatial_tiling/m2/m2.ipynb): the
        # file's column 9 with its flux times 1.15; 1114 stars of the earlier
        # region are then brighter than 22.130
        rl, rm = f606w(d, column=9, flux_factor=1.15)
    else:
        t = d["truths"]["law"]
        rl = np.asarray(t["locs"], dtype=np.float64)
        rm = np.asarray(t["V"] if reference == "vground" else 22.5 - 2.5 * np.log10(t["flux"]), dtype=np.float64)  # fmt: skip
    ok = np.isfinite(rm)
    rl, rm = rl[ok], rm[ok]
    dl = o["locs"].cpu().double().numpy()
    dm = 22.5 - 2.5 * np.log10(o["fluxes"].cpu().double().numpy() * d["flux_to_r"])
    cat = o["cat"].cpu().numpy()
    valid = d["valid"].cpu().numpy()
    if drop_masked:
        k = on_valid(dl, valid)
        dl, dm, cat = dl[k], dm[k], cat[k]
        k = on_valid(rl, valid)
        rl, rm = rl[k], rm[k]
    d_in, r_in = inside(dl, rect), inside(rl, rect)
    order = np.argsort(cat, kind="stable")
    bounds = np.searchsorted(cat[order], np.arange(o["num_catalogs"] + 1))
    rows = []
    for c in range(o["num_catalogs"]):
        i = order[bounds[c] : bounds[c + 1]]
        rows.append(score_catalog(dl[i], dm[i], d_in[i], rl, rm, r_in, cut, one_to_one, pool))  # fmt: skip
    a = np.array(rows)
    return dict(
        precision=a[:, 0].mean(),
        recall=a[:, 1].mean(),
        f1=a[:, 2].mean(),
        f1_sd=a[:, 2].std(),
        stars=a[:, 3].mean(),
        stars_q05=float(np.quantile(a[:, 3], 0.05)),
        stars_q95=float(np.quantile(a[:, 3], 0.95)),
        reference_stars=int((r_in & (rm < cut)).sum()),
        valid_fraction=float(valid[rect[0] : rect[1], rect[2] : rect[3]].mean()),
        catalogs=len(a),
    )


def bliss_rule(o, d, rect, pool_cut=None, count_cut=CUT):
    """The rule of the BLISS code (bliss/encoder/metrics.py with the config of
    case_studies/spatial_tiling/m2, and m2.ipynb there), per sampled catalog:

      reference  column 9 of the Hubble file, flux times 1.15, for the stars
                 inside the region (those brighter than pool_cut, if given)
      matching   one largest one-to-one matching between all those reference
                 stars and all detections inside the region, a pair allowed
                 within 0.5 pixels (Euclidean) and 0.5 magnitude
                 (CatalogMatcher: its assignment cost is the distance plus
                 1e20 for a disallowed pair)
      counted    reference stars brighter than count_cut by their own
                 magnitude and detections brighter than it by theirs
                 (DetectionPerformance drops its faintest flux bin, at most
                 1.4928 nanomaggies, which is magnitude 22.065)
      masking    none

    A largest matching is not unique, so the scores can differ in the third
    decimal from another implementation's."""
    rl, rm = f606w(d, column=9, flux_factor=1.15)
    k = inside(rl, rect) & (rm < (np.inf if pool_cut is None else pool_cut))
    rl, rm = rl[k], rm[k]
    dl = o["locs"].cpu().double().numpy()
    dm = 22.5 - 2.5 * np.log10(o["fluxes"].cpu().double().numpy() * d["flux_to_r"])
    cat = o["cat"].cpu().numpy()
    k = inside(dl, rect)
    dl, dm, cat = dl[k], dm[k], cat[k]
    order = np.argsort(cat, kind="stable")
    bounds = np.searchsorted(cat[order], np.arange(o["num_catalogs"] + 1))
    rows = []
    for c in range(o["num_catalogs"]):
        i = order[bounds[c] : bounds[c + 1]]
        p = pairs(dl[i], dm[i], rl, rm)
        g = csr_matrix((np.ones(len(p), dtype=np.int8), (p[:, 0], p[:, 1])), shape=(len(i), len(rl)))  # fmt: skip
        col = maximum_bipartite_matching(g, perm_type="column")  # per detection
        dc, rc = dm[i] < count_cut, rm < count_cut
        hit_r = np.zeros(len(rl), dtype=bool)
        hit_r[col[col >= 0]] = True
        pr = ((col >= 0) & dc).sum() / max(dc.sum(), 1)
        re = (hit_r & rc).sum() / max(rc.sum(), 1)
        rows.append((pr, re, 2 * pr * re / max(pr + re, 1e-12), dc.sum()))
    a = np.array(rows)
    return dict(
        precision=a[:, 0].mean(),
        recall=a[:, 1].mean(),
        f1=a[:, 2].mean(),
        f1_sd=a[:, 2].std(),
        f1_of_means=2
        * a[:, 0].mean()
        * a[:, 1].mean()
        / (a[:, 0].mean() + a[:, 1].mean()),
        stars=a[:, 3].mean(),
        stars_q05=float(np.quantile(a[:, 3], 0.05)),
        stars_q95=float(np.quantile(a[:, 3], 0.95)),
        reference_stars=int((rm < count_cut).sum()),
        reference_pool=len(rm),
        catalogs=len(a),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--name", required=True)
    ap.add_argument("--rect", type=int, nargs=4, help="frame rows and columns")
    args = ap.parse_args()
    torch.set_num_threads(4)
    os.makedirs(OUT, exist_ok=True)
    o, d = me.load(args.run)
    frame_rect, rect = local_rect(d, args.rect)
    res = {}
    print(f"{args.run}: region {frame_rect} (frame), {o['num_catalogs']} catalogs")
    print(f"{'':12s}{'precision':>10s}{'recall':>8s}{'F1':>7s}{'(sd)':>8s}{'#stars':>9s}{'(5%, 95%)':>15s}{'reference':>11s}")  # fmt: skip
    for name, change in VARIANTS.items():
        r = res[name] = evaluate(o, d, rect, **{**PRIMARY, **change})
        print(f"{name:12s}{r['precision']:10.3f}{r['recall']:8.3f}{r['f1']:7.3f}{r['f1_sd']:8.3f}{r['stars']:9.1f}{'(%d, %d)' % (r['stars_q05'], r['stars_q95']):>15s}{r['reference_stars']:11d}")  # fmt: skip
    for name, kw in (("BLISS rule", dict(pool_cut=22.565)), ("BLISS, all", dict()), ("BLISS 22.130", dict(pool_cut=22.130, count_cut=22.130))):  # fmt: skip
        r = res[name] = bliss_rule(o, d, rect, **kw)
        print(f"{name:12s}{r['precision']:10.3f}{r['recall']:8.3f}{r['f1']:7.3f}{r['f1_sd']:8.3f}{r['stars']:9.1f}{'(%d, %d)' % (r['stars_q05'], r['stars_q95']):>15s}{r['reference_stars']:11d}   pool {r['reference_pool']}")  # fmt: skip
    print(f"unmasked fraction of the region: {res['primary']['valid_fraction']:.3f}")
    with open(os.path.join(OUT, f"earlier_{args.name}.json"), "w") as f:
        json.dump(dict(run=args.run, rect=frame_rect, primary=PRIMARY, results=res), f, indent=1)  # fmt: skip


if __name__ == "__main__":
    main()
