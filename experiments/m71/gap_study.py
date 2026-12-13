#!/usr/bin/env python
"""Where does the gap between real and semi-synthetic results come from?

Development regions only (never the target). Every measure is computed on the
real data and on the semi-synthetic chunks (dev_benchmark.py), where the model
is exact: the semi-synthetic value is what "no problem" looks like.

    gap_study.py corr      C: correlation of residuals by star light and lag
    gap_study.py where     A: where the extra posterior sources are
    gap_study.py psf       B: PSF error from isolated stars
    gap_study.py truth     D: unmatched persistent sources against the catalog

Standard errors resample 32 x 32 blocks (corr, where) or stars (psf).
Writes results/analysis/gap/ and results/figures/gap/.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from messier_shared import cluster  # noqa: E402

cluster.use(os.path.dirname(os.path.abspath(__file__)))  # an M71 script
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import dev_benchmark as db  # noqa: E402
from messier_shared import evaluate as ev  # noqa: E402
from messier_shared import score_runs as me  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402
from messier_shared.common import load_params, make_pixel_model, render_catalog  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "analysis", "gap")
FIGS = os.path.join(HERE, "results", "figures", "gap")
CONFIG, SIZE, BLOCK = db.CONFIG, db.SIZE, 32
LIGHT_EDGES = (0.0, 1.0, 5.0, 20.0, 100.0, float("inf"))  # star light / sky noise
LAGS = (1, 2, 3)
INK, GREY, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"


# ------------------------------------------------------------------ data
def dataset(name):
    return torch.load(os.path.join(rd.OUT, f"{name}.pt"), map_location="cpu", weights_only=False)  # fmt: skip


def pixel_model(d):
    params = dict(load_params(d["params"]), **d.get("params_override", {}))
    return make_pixel_model({**params, "psf_radius": d["psf_radius"]})


_SAT = None


def saturated(d):
    """Which truth stars the preparation carries in the fixed light."""
    global _SAT
    if _SAT is None:
        _SAT = rd.saturated_table(rd.pixel_model())[0]
    t = d["truths"]["law"]
    if d.get("rect") is None:  # synthetic: no saturated stars
        return np.zeros(len(t["locs"]), bool)
    fr = t["locs"] + np.array([d["rect"][0], d["rect"][2]])
    if not len(_SAT):
        return np.zeros(len(fr), bool)
    return (np.abs(fr[:, None, :] - _SAT[None]).max(-1) < 1e-6).any(1)


def truth_image(d):
    """Expected image of the corrected catalog (every star within 16 pixels,
    also those below the prior's limit), the star light in it, and the
    model's noise sd: (rate, star, sd), [H, W] each."""
    pm = pixel_model(d)
    t = d["truths"]["law"]
    keep = ~saturated(d)
    own = render_catalog(pm, t["locs"][keep], t["flux"][keep] / d["flux_to_r"], tuple(d["image"].shape))  # fmt: skip
    rate = own + d["fixed_light"]
    return rate, own - pm.background, pm.variance(rate).sqrt()


def posterior_rates(o, d, num, seed=0):
    pm = pixel_model(d)
    gen = torch.Generator().manual_seed(seed)
    pick = torch.randperm(o["num_catalogs"], generator=gen)[:num]
    cat = o["cat"].long()
    shape = tuple(d["image"].shape)
    rate = torch.stack([render_catalog(pm, o["locs"][cat == c], o["fluxes"][cat == c], shape) for c in pick.tolist()])  # fmt: skip
    rate = rate + d["fixed_light"]
    return rate, pm.variance(rate).sqrt()


def units():
    """(tag, kind, region, dataset, run or None) for the two real regions and
    the nine semi-synthetic chunks."""
    out = []
    for reg in rd.REGIONS:
        out.append((f"real_{reg}", "real", reg, f"new_real_{reg}"))
    for reg, i, _, _ in db.chunks():
        out.append((db.name(reg, i), "semi", reg, db.name(reg, i)))
    return out


def run_of(data_name):
    return torch.load(os.path.join(me.RUNS, f"{data_name}_{CONFIG}_s0.pt"), map_location="cpu", weights_only=False)  # fmt: skip


def boot_ratio(num, den, reps=2000, seed=0):
    """Estimate and block-bootstrap standard error of sum(num) / sum(den);
    num, den [blocks] or [blocks, k]."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    n = len(num)
    idx = np.random.default_rng(seed).integers(0, n, (reps, n))
    with np.errstate(invalid="ignore", divide="ignore"):
        est = num.sum(0) / den.sum(0)
        bs = num[idx].sum(1) / den[idx].sum(1)
    return est, np.nanstd(bs, 0)


# ------------------------------------------------------------------ C
def corr_sums(z, sel, valid, block=BLOCK):
    """Per block, lag and direction: sums of the products needed for the
    correlation of z between pixels `lag` apart, over pairs with both pixels
    unmasked and selected. z [K, H, W] (K residual images, averaged in the
    sums); returns dict of [blocks, lags, 2] arrays."""
    K, H, W = z.shape
    nbh, nbw = -(-H // block), -(-W // block)
    bid = (torch.arange(H)[:, None] // block) * nbw + torch.arange(W)[None] // block
    ok = valid & sel
    keys = ("n", "x", "y", "xx", "yy", "xy")
    out = {k: np.zeros((nbh * nbw, len(LAGS), 2)) for k in keys}
    for li, lag in enumerate(LAGS):
        for di in (0, 1):  # along rows (vertical neighbours), along columns
            if di == 0:
                a, b, m, bb = z[:, lag:], z[:, :-lag], ok[lag:] & ok[:-lag], bid[lag:]
            else:
                a, b, m, bb = z[:, :, lag:], z[:, :, :-lag], ok[:, lag:] & ok[:, :-lag], bid[:, lag:]  # fmt: skip
            x, y, ids = a[:, m].double(), b[:, m].double(), bb[m]
            for k, v in (("n", torch.ones_like(x)), ("x", x), ("y", y), ("xx", x * x), ("yy", y * y), ("xy", x * y)):  # fmt: skip
                s = torch.zeros(nbh * nbw, dtype=torch.float64).index_add_(0, ids, v.mean(0))  # fmt: skip
                out[k][:, li, di] = s.numpy()
    return out


def corr_from(S, idx=None):
    """Correlation [lags, 2] from summed (optionally resampled) block sums."""
    T = {k: (v.sum(0) if idx is None else v[idx].sum(0)) for k, v in S.items()}
    n = np.maximum(T["n"], 1)
    mx, my = T["x"] / n, T["y"] / n
    cov = T["xy"] / n - mx * my
    with np.errstate(invalid="ignore", divide="ignore"):
        return cov / np.sqrt((T["xx"] / n - mx**2) * (T["yy"] / n - my**2))


def sky_patches(size=96, margin=24, num=12, seed=3):
    """Patches of the frame outside the Hubble footprint (hence far from the
    cluster's core and from the target): residuals about the pipeline's sky
    with stars clipped out. A pure-noise reference, as far as the frame has
    one: faint field stars remain."""
    from messier_shared import regions as rg
    from messier_shared import sdss
    from scipy import ndimage

    F = sdss.load_frame()
    model = rd.pixel_model()
    counts, sky = F["counts"], F["sky"]
    R, C = counts.shape
    allowed = ~rg.footprint() & ~rg.forbidden()
    bad = sdss.load_fpm("SATUR") | sdss.load_fpm("INTERP") | sdss.load_fpm("CR")
    rng = np.random.default_rng(seed)
    cands = [(r, c) for r in range(margin, R - size - margin, size) for c in range(margin, C - size - margin, size) if allowed[r : r + size, c : c + size].all()]  # fmt: skip
    # the faintest patches (fewest stars)
    cands.sort(key=lambda rc: np.median(counts[rc[0] : rc[0] + size, rc[1] : rc[1] + size] - sky[rc[0] : rc[0] + size, rc[1] : rc[1] + size]))  # fmt: skip
    del rng
    out = []
    for r, c in cands[:num]:
        sl = (slice(r, r + size), slice(c, c + size))
        x = counts[sl] - sky[sl]
        level = np.median(x)
        var = (sky[sl] + level) / model["gain"] + model["dark_variance"]
        z = (x - level) / np.sqrt(var)
        star = ndimage.binary_dilation(ndimage.gaussian_filter(z, 1.5) > 0.8, iterations=3)  # fmt: skip
        ok = ~star & ~ndimage.binary_dilation(bad[sl], iterations=3)
        out.append((torch.from_numpy(z).float()[None], torch.from_numpy(ok), (r, c)))
    return out


def corr(num=20):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    torch.set_num_threads(4)
    bins = list(zip(LIGHT_EDGES[:-1], LIGHT_EDGES[1:]))
    acc = {}  # (kind, region, about, bin) -> list of block-sum dicts

    def add(key, S):
        acc.setdefault(key, []).append(S)

    for tag, kind, reg, dn in units():
        d = dataset(dn)
        o = run_of(dn)
        image, valid = d["image"], d["valid"]
        rate_t, star, sd_t = truth_image(d)
        light = star / float(pixel_model(d).variance(torch.tensor(float(pixel_model(d).background))).sqrt())  # fmt: skip
        z_t = ((image - rate_t) / sd_t)[None]
        rate_p, sd_p = posterior_rates(o, d, num)
        z_p = (image[None] - rate_p) / sd_p
        for about, z in (("truth", z_t), ("posterior", z_p)):
            add((kind, reg, about, "all"), corr_sums(z, torch.ones_like(valid), valid))
            for lo, hi in bins:
                add((kind, reg, about, f"{lo:g}-{hi:g}"), corr_sums(z, (light >= lo) & (light < hi), valid))  # fmt: skip
        print(f"{tag}: done", flush=True)
    for z, ok, _ in sky_patches():
        add(("frame", "sky", "sky level", "all"), corr_sums(z, torch.ones_like(ok), ok))
    res = {}
    for key, parts in acc.items():
        S = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        use = S["n"][:, 0, 0] > 0
        S = {k: v[use] for k, v in S.items()}
        n = len(S["n"])
        idx = np.random.default_rng(0).integers(0, n, (1000, n))
        est = corr_from(S)
        bs = np.array([corr_from(S, i) for i in idx])
        res[" | ".join(key)] = dict(blocks=int(n), pairs=float(S["n"][:, 0].sum(0).mean()), corr=est.tolist(), se=np.nanstd(bs, 0).tolist())  # fmt: skip
    with open(os.path.join(OUT, "corr.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\ncorrelation of standardised residuals between pixels 1, 2, 3 apart (mean of the two directions; standard error over blocks)")  # fmt: skip
    print("lag-1 by direction is given as [vertical neighbours, horizontal neighbours]")
    for key, r in res.items():
        c, s = np.array(r["corr"]), np.array(r["se"])
        m = c.mean(1)
        ms = np.sqrt((s**2).sum(1)) / 2
        print(f"  {key:46s} pairs {r['pairs']:9.0f}  " + "  ".join(f"lag {lag}: {m[i]:+.4f} ({ms[i]:.4f})" for i, lag in enumerate(LAGS)) + f"   lag-1 [{c[0, 0]:+.4f}, {c[0, 1]:+.4f}]")  # fmt: skip
    return res


# ------------------------------------------------------------------ A
def cell_table(o, size=8, num_match=50, seed=0):
    """Per 8 x 8 cell of a (masked-source-free) run: posterior mean count and
    true count, in all and by magnitude range, and the posterior mean number
    of unmatched posterior sources and of unmatched true sources."""
    o = ev.drop_masked(o)
    H, W = o["shape"]
    nh, nw = H // size, W // size
    U = nh * nw
    P = o["num_catalogs"]
    idx = lambda x: (x[:, 0] // size).long() * nw + (x[:, 1] // size).long()  # noqa: E731
    m, tm = ev.inside(o["locs"], (H, W)), ev.inside(o["true_locs"], (H, W))
    em, tmag = ev.mags(o["fluxes"]), ev.mags(o["true_fluxes"])
    out = {}
    for name, lo, hi in (("all", -99, 99), ("<19", -99, 19), ("19-21", 19, 21), ("21-22", 21, 22), ("22-23", 22, 23), ("23-24", 23, 99)):  # fmt: skip
        e, t = m & (em >= lo) & (em < hi), tm & (tmag >= lo) & (tmag < hi)
        out[f"est {name}"] = torch.zeros(U, dtype=torch.float64).index_add_(0, idx(o["locs"][e]), torch.full((int(e.sum()),), 1.0 / P, dtype=torch.float64))  # fmt: skip
        out[f"true {name}"] = torch.bincount(idx(o["true_locs"][t]), minlength=U).double()  # fmt: skip
    gen = torch.Generator().manual_seed(seed)
    pick = torch.randperm(P, generator=gen)[:num_match].tolist()
    cat = o["cat"].long()
    un_e, un_t = (
        torch.zeros(U, dtype=torch.float64),
        torch.zeros(U, dtype=torch.float64),
    )
    unmatched = []  # (loc, mag) of unmatched posterior sources inside
    for c in pick:
        rows = cat == c
        el, emg = o["locs"][rows], em[rows]
        a, b = ev.match(o["true_locs"], tmag, el, emg)
        ein = ev.inside(el, (H, W))
        un_e.index_add_(0, idx(el[ein & ~b]), torch.full((int((ein & ~b).sum()),), 1.0 / len(pick), dtype=torch.float64))  # fmt: skip
        un_t.index_add_(0, idx(o["true_locs"][tm & ~a]), torch.full((int((tm & ~a).sum()),), 1.0 / len(pick), dtype=torch.float64))  # fmt: skip
        unmatched.append(torch.cat([el[ein & ~b], emg[ein & ~b, None]], 1))
    out["unmatched est"], out["unmatched true"] = un_e, un_t
    return out, torch.cat(unmatched), len(pick)


def where():
    from scipy import ndimage

    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    torch.set_num_threads(4)
    rows = []  # one per cell
    near = {"real": [], "semi": []}  # unmatched posterior sources vs true stars
    ncat = {}
    for reg, i, off, rect in db.chunks():
        n = db.name(reg, i)
        ds = dataset(n)
        os_, dreal = run_of(n), dataset(f"new_real_{reg}")
        oreal = run_of(f"new_real_{reg}")
        semi = me.with_truth(os_, ds, "law")
        real = db.window(me.with_truth(oreal, dreal, "law"), off)
        assert torch.equal(real["valid"], semi["valid"])
        ts, us, ks = cell_table(semi)
        tr, ur, kr = cell_table(real)
        assert torch.equal(ts["true all"], tr["true all"])  # the same truth
        # covariates per cell, from the truth's model image of the chunk
        rate, star, sd = truth_image(ds)
        valid = ds["valid"]

        def cells(x):
            return x.reshape(SIZE // 8, 8, SIZE // 8, 8).permute(0, 2, 1, 3).reshape(-1, 64)  # fmt: skip

        vfrac = cells(valid.float()).mean(1)
        sky_sd = float(pixel_model(ds).variance(torch.tensor(float(pixel_model(ds).background))).sqrt())  # fmt: skip
        light = cells(star / sky_sd).median(1).values
        dmask = torch.from_numpy(ndimage.distance_transform_edt(valid.numpy())).float()
        dmask = cells(dmask).mean(1)
        t = ds["truths"]["law"]
        tl, tmg = torch.as_tensor(t["locs"], dtype=torch.float32), 22.5 - 2.5 * np.log10(t["flux"])  # fmt: skip
        cy = torch.arange(SIZE // 8) * 8 + 4.0
        centres = torch.stack(torch.meshgrid(cy, cy, indexing="ij"), -1).reshape(-1, 2)
        dbright = {}
        for lim in (17.0, 19.0):
            b = tl[torch.from_numpy(tmg < lim)]
            dbright[lim] = (centres[:, None] - b[None]).norm(dim=-1).min(1).values if len(b) else torch.full((len(centres),), 99.0)  # fmt: skip
        zr = (dreal["image"][off[0] : off[0] + SIZE, off[1] : off[1] + SIZE] - truth_image_real(dreal, off)) / sd  # fmt: skip
        chi = (cells(zr**2) * cells(valid.float())).sum(1) / cells(valid.float()).sum(1).clamp(min=1)  # fmt: skip
        bi = (torch.arange(64) // 8 * 8 // BLOCK) * 2 + (
            torch.arange(64) % 8 * 8 // BLOCK
        )
        for u in range(64):
            if vfrac[u] < 0.5:
                continue
            row = dict(region=reg, chunk=i, block=f"{reg}{i}_{int(bi[u])}", light=float(light[u]), dmask=float(dmask[u]), d17=float(dbright[17.0][u]), d19=float(dbright[19.0][u]), chi=float(chi[u]), ntrue=float(tr["true all"][u]))  # fmt: skip
            for k in tr:
                row[f"real {k}"], row[f"semi {k}"] = float(tr[k][u]), float(ts[k][u])
            rows.append(row)
        # unmatched posterior sources: distance to the nearest true star of any
        # brightness, and to the nearest one brighter than 19
        for kind, u in (("real", ur), ("semi", us)):
            dall = (u[:, None, :2] - tl[None]).norm(dim=-1)
            bright = torch.from_numpy(tmg < 19.0)
            near[kind].append(torch.stack([u[:, 2], dall.min(1).values, dall[:, bright].min(1).values if bright.any() else torch.full((len(u),), 99.0), torch.full((len(u),), float(reg == "sparse"))], 1))  # fmt: skip
        ncat[n] = (kr, ks)
        print(f"{n}: done", flush=True)
    torch.save(dict(rows=rows, near={k: torch.cat(v) for k, v in near.items()}, per_catalog=50), os.path.join(OUT, "where.pt"))  # fmt: skip
    where_report()


_REAL_TRUTH = {}


def truth_image_real(dreal, off):
    key = dreal["name"]
    if key not in _REAL_TRUTH:
        _REAL_TRUTH[key] = truth_image(dreal)[0]
    a, b = off
    return _REAL_TRUTH[key][a : a + SIZE, b : b + SIZE]


def where_report():
    R = torch.load(os.path.join(OUT, "where.pt"), weights_only=False)
    rows = R["rows"]
    blocks = sorted({r["block"] for r in rows})
    bidx = np.array([blocks.index(r["block"]) for r in rows])
    reg = np.array([r["region"] for r in rows])
    get = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    lines = []

    def per_block(v, sel):
        return np.bincount(bidx[sel], weights=v[sel], minlength=len(blocks))

    def mean_se(v, sel):
        num, den = per_block(v, sel), per_block(np.ones(len(v)), sel)
        keep = den > 0
        e, s = boot_ratio(num[keep], den[keep])
        return float(e), float(s), int(sel.sum())

    lines.append(f"{len(rows)} cells of 8 x 8 px in {len(blocks)} blocks; gap = (real - truth) - (semi-synthetic - truth) = real - semi-synthetic posterior mean count, per cell; standard errors over 32 px blocks")  # fmt: skip
    lines.append("")
    lines.append("| | cells | real - truth | semi - truth | gap (real - semi) | gap in unmatched posterior sources | gap in unmatched true stars |")  # fmt: skip
    lines.append("|---|---|---|---|---|---|---|")
    for name, sel in (("both regions", np.ones(len(rows), bool)), ("dense", reg == "dense"), ("sparse", reg == "sparse")):  # fmt: skip
        f = lambda v: "{:+.3f} ({:.3f})".format(*mean_se(v, sel)[:2])  # noqa: E731
        lines.append(f"| {name} | {int(sel.sum())} | {f(get('real est all') - get('real true all'))} | {f(get('semi est all') - get('semi true all'))} | {f(get('real est all') - get('semi est all'))} | {f(get('real unmatched est') - get('semi unmatched est'))} | {f(get('real unmatched true') - get('semi unmatched true'))} |")  # fmt: skip
    lines += ["", "Gap by magnitude of the posterior sources (per cell):", "", "| region | <19 | 19-21 | 21-22 | 22-23 | 23-24 |", "|---|---|---|---|---|---|"]  # fmt: skip
    for name, sel in (("dense", reg == "dense"), ("sparse", reg == "sparse")):
        lines.append(f"| {name} | " + " | ".join("{:+.3f} ({:.3f})".format(*mean_se(get(f"real est {m}") - get(f"semi est {m}"), sel)[:2]) for m in ("<19", "19-21", "21-22", "22-23", "23-24")) + " |")  # fmt: skip
    gap = get("real est all") - get("semi est all")
    covs = dict(light=("median star light / sky noise", get("light")), d17=("distance to nearest star brighter than 17 (px)", get("d17")), d19=("distance to nearest star brighter than 19 (px)", get("d19")), dmask=("mean distance to a masked pixel (px)", get("dmask")), chi=("mean squared residual about the truth (real image)", get("chi")), ntrue=("true stars in the cell", get("ntrue")))  # fmt: skip
    lines += ["", "Gap by thirds of each covariate (cells of both regions; thirds within region, then pooled):", "", "| covariate | lowest third | middle third | highest third | highest - lowest |", "|---|---|---|---|---|"]  # fmt: skip
    for k, (lab, v) in covs.items():
        third = np.zeros(len(v), int)
        for r_ in ("dense", "sparse"):
            s = reg == r_
            q = np.quantile(v[s], [1 / 3, 2 / 3])
            third[s] = np.searchsorted(q, v[s], side="right")
        cells_ = []
        ests = []
        for j in range(3):
            e, s, n = mean_se(gap, third == j)
            ests.append((e, s))
            cells_.append(f"{e:+.3f} ({s:.3f}) [median {np.median(v[third == j]):.2f}]")
        # paired over blocks: difference of the two ratio estimates
        num_h, den_h = per_block(gap, third == 2), per_block(np.ones(len(gap)), third == 2)  # fmt: skip
        num_l, den_l = per_block(gap, third == 0), per_block(np.ones(len(gap)), third == 0)  # fmt: skip
        idx = np.random.default_rng(0).integers(0, len(blocks), (2000, len(blocks)))
        with np.errstate(invalid="ignore", divide="ignore"):
            bs = num_h[idx].sum(1) / den_h[idx].sum(1) - num_l[idx].sum(1) / den_l[idx].sum(1)  # fmt: skip
        dhl = ests[2][0] - ests[0][0]
        se = float(np.nanstd(bs))
        lines.append(f"| {lab} | " + " | ".join(cells_) + f" | {dhl:+.3f} ({se:.3f}){'*' if abs(dhl) > 2 * se else ''} |")  # fmt: skip
    # joint regression of the gap on standardised covariates, cluster bootstrap
    X = np.column_stack([np.ones(len(gap)), (reg == "sparse").astype(float)] + [(np.log1p(v) - np.log1p(v).mean()) / np.log1p(v).std() for _, v in covs.values()])  # fmt: skip
    names = ["intercept (dense)", "sparse"] + [f"log(1 + {k})" for k in covs]
    beta = np.linalg.lstsq(X, gap, rcond=None)[0]
    members = [np.nonzero(bidx == b)[0] for b in range(len(blocks))]
    rng = np.random.default_rng(1)
    bs = []
    for _ in range(2000):
        ii = np.concatenate([members[b] for b in rng.integers(0, len(blocks), len(blocks))])  # fmt: skip
        bs.append(np.linalg.lstsq(X[ii], gap[ii], rcond=None)[0])
    se = np.std(bs, 0)
    lines += ["", "Joint linear regression of the gap on the covariates (log(1 + x), standardised: coefficient = change in gap per standard deviation; standard errors resample blocks):", "", "| term | coefficient |", "|---|---|"]  # fmt: skip
    for n_, b_, s_ in zip(names, beta, se):
        lines.append(
            f"| {n_} | {b_:+.3f} ({s_:.3f}){'*' if abs(b_) > 2 * s_ else ''} |"
        )
    # unmatched posterior sources near true stars
    lines += ["", "Unmatched posterior sources (per catalog and chunk; 50 catalogs per run) by distance to the nearest true star brighter than 19 and by magnitude:", "", "| region | where | magnitude | real | semi-synthetic | real / semi |", "|---|---|---|---|---|---|"]  # fmt: skip
    for r_, flag, nch in (("dense", 0.0, 5), ("sparse", 1.0, 4)):
        for lab, lo, hi in (("< 1.5 px from a bright star", 0, 1.5), ("1.5-4 px", 1.5, 4), ("4-8 px", 4, 8), ("> 8 px", 8, 1e9)):  # fmt: skip
            for mlab, mlo, mhi in (
                ("< 21", -99, 21),
                ("21-23", 21, 23),
                ("23-24", 23, 99),
            ):
                c = {}
                for kind in ("real", "semi"):
                    u = R["near"][kind]
                    s = (u[:, 3] == flag) & (u[:, 2] >= lo) & (u[:, 2] < hi) & (u[:, 0] >= mlo) & (u[:, 0] < mhi)  # fmt: skip
                    c[kind] = float(s.sum()) / R["per_catalog"] / nch
                lines.append(f"| {r_} | {lab} | {mlab} | {c['real']:.2f} | {c['semi']:.2f} | {c['real'] / max(c['semi'], 1e-9):.2f} |")  # fmt: skip
    text = "\n".join(lines)
    print(text)
    open(os.path.join(OUT, "where.md"), "w").write(text + "\n")


# ------------------------------------------------------------------ B
HALF = 5  # stamps of 11 x 11 pixels
MAG_BINS = ((14.0, 17.0), (17.0, 18.0), (18.0, 19.0), (19.0, 20.0), (20.0, 21.0))


def fit_stars(d, min_iso=10.0):
    """Fit amplitude and position of isolated catalog stars on their own
    stamps, everything else (other catalog stars, fixed light, background)
    held at the model's expectation for the catalog.

    Weighted least squares with the model's full variance (photon and read
    noise plus (noise_c x star light)^2, so that the bright core is not
    over-weighted), Gauss-Newton from the catalog's flux and position; the
    leverage of every pixel is kept, to correct the residuals for the three
    fitted parameters. Isolated: within 3 pixels of the star, its
    own model light is at least min_iso times that of all other catalog stars.

    Returns one dict per star: mag, alpha (fitted / catalog flux), shift
    [2] (pixels), their standard errors from the fit, and on the stamp the
    residual, the fitted star light, the photon variance and the mask."""
    pm = pixel_model(d)
    model = rd.pixel_model()
    image, valid = d["image"].double(), d["valid"]
    H, W = image.shape
    rate, star, _ = truth_image(d)
    rate, star = rate.double(), star.double()
    t = d["truths"]["law"]
    sat = saturated(d)
    mag = 22.5 - 2.5 * np.log10(t["flux"])
    n = 2 * HALF + 1
    yy, xx = torch.meshgrid(
        torch.arange(n) - HALF, torch.arange(n) - HALF, indexing="ij"
    )
    core = (yy**2 + xx**2) <= 9

    def psf(loc, origin):
        return pm.contribution_flat(torch.as_tensor(loc, dtype=torch.float32)[None], torch.ones(1), origin[None], n, n)[0].double()  # fmt: skip

    out = []
    for k in np.nonzero(~sat & (mag >= MAG_BINS[0][0]) & (mag < MAG_BINS[-1][1]))[0]:
        loc = t["locs"][k]
        i0, j0 = int(np.floor(loc[0])), int(np.floor(loc[1]))
        if i0 - HALF < 0 or j0 - HALF < 0 or i0 + HALF >= H or j0 + HALF >= W:
            continue
        sl = (slice(i0 - HALF, i0 + HALF + 1), slice(j0 - HALF, j0 + HALF + 1))
        m = valid[sl]
        if m.float().mean() < 0.95 or not m[core].all():
            continue
        origin = torch.tensor([i0 - HALF, j0 - HALF], dtype=torch.float32)
        f0 = float(t["flux"][k] / d["flux_to_r"])
        own0 = f0 * psf(loc, origin)
        others = star[sl] - own0
        if own0[core].sum() < min_iso * others[core].clamp(min=0).sum():
            continue
        y = image[sl] - (rate[sl] - own0)  # the star's own light, observed
        a, pos = f0, np.array(loc, float)
        for _ in range(4):
            P0 = psf(pos, origin)
            dr = (psf(pos + [0.02, 0], origin) - psf(pos - [0.02, 0], origin)) / 0.04
            dc = (psf(pos + [0, 0.02], origin) - psf(pos - [0, 0.02], origin)) / 0.04
            var = (rate[sl] - own0 + a * P0).clamp(min=1.0) / model["gain"] + model["dark_variance"]  # fmt: skip
            X = torch.stack([P0, a * dr, a * dc], -1)[m]  # d/da, d/dshift
            w = 1.0 / (var + (model["noise_c"] * (star[sl] - own0 + a * P0)) ** 2)[m]
            A = X.T @ (X * w[:, None])
            b = X.T @ ((y - a * P0)[m] * w)
            step = torch.linalg.solve(A, b)
            a += float(step[0])
            pos = pos + step[1:].numpy().clip(-0.5, 0.5)
        if not np.isfinite(a) or a <= 0:
            continue
        P0 = psf(pos, origin)
        var = (rate[sl] - own0 + a * P0).clamp(min=1.0) / model["gain"] + model[
            "dark_variance"
        ]
        cov = torch.linalg.inv(A)
        lev = torch.zeros(n, n, dtype=torch.float64)
        lev[m] = ((X @ cov) * X).sum(1) * w
        out.append(dict(lev=lev.float(), all_light=(star[sl] - own0 + a * P0).float(), mag=float(mag[k]), alpha=a / f0, shift=pos - np.array(loc, float), alpha_se=float(cov[0, 0].sqrt()) / f0, shift_se=cov.diagonal()[1:].sqrt().numpy(), resid=(y - a * P0).float(), light=(a * P0).float(), var=var.float(), mask=m.clone(), sd_cat=np.nan, frac=pos - np.floor(pos)))  # fmt: skip
    return out


def psf_summary(stars, sky_sd):
    """From fitted stars: the catalog's flux and position errors, and the PSF
    error as a fraction of the star's light on pixels where that light is at
    least 20 times the sky noise."""
    if len(stars) < 4:
        return None
    alpha = np.array([s["alpha"] for s in stars])
    dm = -2.5 * np.log10(alpha)
    sh = np.array([s["shift"] for s in stars])
    c0 = rd.pixel_model()["noise_c"]
    n = len(stars)
    num, den, sel = np.zeros(n), np.zeros(n), []
    for q, s in enumerate(stars):
        b = s["mask"] & (s["light"] > 20 * sky_sd)
        sel.append(b)
        if b.any():
            L, v = s["all_light"][b].double(), s["var"][b].double()
            # score weights of a variance v + c^2 L^2 at c = c0; residuals
            # corrected for the fit by their leverage
            w = 1.0 / (v + (c0 * L) ** 2) ** 2
            r2 = s["resid"][b].double() ** 2 / (1.0 - s["lev"][b].double()).clamp(
                min=0.2
            )
            num[q], den[q] = float((w * L**2 * (r2 - v)).sum()), float((w * L**4).sum())
    sgn = lambda v: np.sign(v) * np.sqrt(np.abs(v))  # noqa: E731
    c2 = num.sum() / den.sum()
    jack = np.array([(num.sum() - num[q]) / (den.sum() - den[q]) for q in range(n)])
    c2_se = np.sqrt((n - 1) / n * ((jack - jack.mean()) ** 2).sum())
    # the part of the fractional residual common to all stars: per pixel, the
    # mean over pairs of different stars of the product of their fractional
    # residuals (unbiased for the square of the common part), jackknifed
    eps = torch.stack([torch.where(b, s["resid"] / s["light"].clamp(min=1e-6), torch.zeros(())) for s, b in zip(stars, sel)]).double()  # fmt: skip
    wts = torch.stack([torch.where(b, s["light"] ** 2 / (s["var"] + (c0 * s["all_light"]) ** 2), torch.zeros(())) for s, b in zip(stars, sel)]).double()  # fmt: skip

    def common(keep):
        e, w = eps[keep], wts[keep]
        S1, S2, W1, W2 = (w * e).sum(0), (w**2 * e**2).sum(0), w.sum(0), (w**2).sum(0)
        ok = (W1**2 - W2) > 0
        m2 = torch.where(
            ok, (S1**2 - S2) / (W1**2 - W2).clamp(min=1e-12), torch.zeros(())
        )
        return float((m2 * W1)[ok].sum() / W1[ok].sum())

    every = np.arange(n)
    cc2 = common(every)
    jc = np.array([common(every[every != q]) for q in range(n)])
    cc2_se = np.sqrt((n - 1) / n * ((jc - jc.mean()) ** 2).sum())
    mean_eps = (eps * wts).sum(0) / wts.sum(0).clamp(min=1e-9)
    mean_eps = torch.where(wts.sum(0) > 0, mean_eps, torch.full((), float("nan"), dtype=torch.float64))  # fmt: skip
    mad = lambda v: 1.4826 * np.median(np.abs(v - np.median(v)))  # noqa: E731
    return dict(
        n=len(stars), pixels=int(sum(int(b.sum()) for b in sel)),
        dmag_median=float(np.median(dm)), dmag_se=float(mad(dm) / np.sqrt(len(dm)) * 1.2533),
        dmag_sd=float(mad(dm)), dmag_fit_sd=float(np.median([1.0857 * s["alpha_se"] / s["alpha"] for s in stars])),
        dmag_cat_sd=float(np.nanmedian([s["sd_cat"] for s in stars])),
        frac_dmag_gt_half=float((np.abs(dm) > 0.5).mean()),
        shift_mean=sh.mean(0).tolist(), shift_mean_se=(sh.std(0) / np.sqrt(len(sh))).tolist(),
        shift_sd=[float(mad(sh[:, 0])), float(mad(sh[:, 1]))], shift_fit_sd=np.median([s["shift_se"] for s in stars], 0).tolist(),
        frac_shift_gt_half=float((np.hypot(*sh.T) > 0.5).mean()),
        c=float(sgn(c2)), c_lo=float(sgn(c2 - c2_se)), c_hi=float(sgn(c2 + c2_se)), c2=float(c2), c2_se=float(c2_se),
        c_common=float(sgn(cc2)), c_common_lo=float(sgn(cc2 - cc2_se)), c_common_hi=float(sgn(cc2 + cc2_se)), cc2=float(cc2), cc2_se=float(cc2_se),
        mean_eps=mean_eps,
    )  # fmt: skip


def psf():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    torch.set_num_threads(4)
    S = {}
    sky = {}
    for tag, kind, reg, dn in units() + [(f"final_syn_{k}", "synthetic", "prior", f"final_syn_{k}") for k in range(32)]:  # fmt: skip
        d = dataset(dn)
        pm = pixel_model(d)
        sky[(kind, reg)] = float(pm.variance(torch.tensor(float(pm.background))).sqrt())
        st = fit_stars(d)
        S.setdefault((kind, reg), []).extend(st)
        if kind != "synthetic":
            print(f"{tag}: {len(st)} isolated stars fitted", flush=True)
    print(f"synthetic images: {len(S[('synthetic', 'prior')])} isolated stars fitted")
    noise_c = rd.pixel_model()["noise_c"]
    res, lines = {}, []
    lines.append(f"Isolated catalog stars, amplitude and position fitted on 11 x 11 stamps. PSF error c: residual beyond photon and read noise as a fraction of the star's light, on pixels brighter than 20 x sky noise (the model allows c = {noise_c:.4f}, independent between pixels). 'common' is the part shared by all stars of the group. Brackets: plus and minus one jackknife standard error (over stars) of the squared quantity; a negative value means a negative estimate of the square.")  # fmt: skip
    lines += ["", "| data | region | magnitude | stars | PSF error c | common part | flux: median fitted - catalog (mag) | flux scatter (mag) [fit noise; catalog sd] | position shift mean (row, col) px | position scatter px [fit noise] | beyond 0.5 mag / 0.5 px |", "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for (kind, reg), stars in S.items():
        for lo, hi in MAG_BINS + ((MAG_BINS[0][0], 19.0),):
            sub = [s for s in stars if lo <= s["mag"] < hi]
            r = psf_summary(sub, sky[(kind, reg)])
            if r is None:
                continue
            res[f"{kind} | {reg} | {lo:g}-{hi:g}"] = r
            lines.append(f"| {kind} | {reg} | {lo:g}-{hi:g} | {r['n']} | {r['c']:.4f} [{r['c_lo']:.4f}, {r['c_hi']:.4f}] | {r['c_common']:.4f} [{r['c_common_lo']:.4f}, {r['c_common_hi']:.4f}] | {r['dmag_median']:+.3f} ({r['dmag_se']:.3f}) | {r['dmag_sd']:.3f} [{r['dmag_fit_sd']:.3f}; {r['dmag_cat_sd']:.3f}] | {r['shift_mean'][0]:+.3f} ({r['shift_mean_se'][0]:.3f}), {r['shift_mean'][1]:+.3f} ({r['shift_mean_se'][1]:.3f}) | {r['shift_sd'][0]:.3f}, {r['shift_sd'][1]:.3f} [{r['shift_fit_sd'][0]:.3f}, {r['shift_fit_sd'][1]:.3f}] | {r['frac_dmag_gt_half']:.3f} / {r['frac_shift_gt_half']:.3f} |")  # fmt: skip
    text = "\n".join(lines)
    print(text)
    open(os.path.join(OUT, "psf.md"), "w").write(text + "\n")
    torch.save(dict(summary=res, stars={f"{k[0]}_{k[1]}": [{q: v for q, v in s.items() if q not in ("resid", "light", "var", "mask")} for s in st] for k, st in S.items()}), os.path.join(OUT, "psf.pt"))  # fmt: skip
    # stacked fractional residual, stars brighter than 19
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in (("real", "dense"), ("real", "sparse"), ("semi", "dense"), ("semi", "sparse"), ("synthetic", "prior")) if f"{k[0]} | {k[1]} | 14-19" in res]  # fmt: skip
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 4.2))
    for ax, k in zip(np.atleast_1d(axes), keys):
        r = res[f"{k[0]} | {k[1]} | 14-19"]
        im = ax.imshow(r["mean_eps"].numpy(), cmap="RdBu_r", vmin=-0.06, vmax=0.06, extent=(-HALF - 0.5, HALF + 0.5, HALF + 0.5, -HALF - 0.5))  # fmt: skip
        ax.set_title(f"{k[0]}, {k[1]}: {r['n']} stars", fontsize=9, color=INK)
        ax.set_xlabel("columns from the star's pixel", fontsize=8, color=GREY)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("Mean residual / star light after fitting amplitude and position (isolated stars brighter than 19; blank where the light is below 20 x sky noise)", fontsize=9, color=INK)  # fmt: skip
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "psf_stack.png"), dpi=140)


# ------------------------------------------------------------------ D
CLASSES = (
    "matched",
    "catalog star at the position, flux off by > 0.5 mag",
    "second source on an already matched star",
    "catalog star 0.5-1.5 px away",
    "sub-limit star at the position",
    "entry dropped for a missing band, within 1 px",
    "sub-limit star 0.5-1.5 px away",
    "nothing within 1.5 px",
)


def full_catalog(d):
    """Everything the Hubble catalog has near a real or semi-synthetic
    dataset, in its coordinates: the truth's kept stars, its stars below the
    prior's limit, and the raw entries the truth leaves out because V or I
    is missing."""
    from messier_shared import photometry as ph

    t = d["truths"]["law"]
    keep = rd.truth_keep(d, t)
    mag = 22.5 - 2.5 * np.log10(t["flux"])
    c = ph.hubble_full()
    r0, r1, c0, c1 = d["rect"]
    lost = ~((c["V"] < 99) & (c["I"] < 99))
    ll = c["locs"][lost] - np.array([r0, c0], float)
    near = (ll[:, 0] > -16) & (ll[:, 0] < r1 - r0 + 16) & (ll[:, 1] > -16) & (ll[:, 1] < c1 - c0 + 16)  # fmt: skip
    tt = lambda x: torch.as_tensor(x, dtype=torch.float32)  # noqa: E731
    return dict(kept=tt(t["locs"][keep]), kept_mag=tt(mag[keep]), faint=tt(t["locs"][~keep]), lost=tt(ll[near]), raw_total=int(len(t["locs"])) + int(near.sum()))  # fmt: skip


def nearest(a, b):
    if len(b) == 0 or len(a) == 0:
        return torch.full((len(a),), 99.0)
    return (a[:, None] - b[None]).norm(dim=-1).min(1).values


def persistent(
    o, cat_full, valid, shape, offset=(0.0, 0.0), refs=5, others=200, seed=0
):
    """Posterior sources of `refs` catalogs that most other catalogs also
    have (a source within 0.5 px and 0.5 mag in at least half of `others`),
    classified against the catalog. offset shifts the sources (wrapping
    inside the image) before classification: the rates of chance alignment.

    Returns rows [n, 5]: row, col, magnitude, class, weight (1 / refs)."""
    H, W = shape
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(o["num_catalogs"], generator=gen)
    ref, oth = perm[:refs].tolist(), perm[refs : refs + others].tolist()
    cat = o["cat"].long()
    em = ev.mags(o["fluxes"] * 1.0)
    in_oth = torch.isin(cat, torch.tensor(oth))
    ol, om, oc = o["locs"][in_oth], em[in_oth], cat[in_oth]
    rows = []
    for c in ref:
        m = cat == c
        el, emg = o["locs"][m], em[m]
        ins = ev.inside(el, (H, W))
        i, j = el[:, 0].floor().long().clamp(0, H - 1), el[:, 1].floor().long().clamp(0, W - 1)  # fmt: skip
        ins &= valid[i, j]
        # persistence
        close = ((el[:, None] - ol[None]).norm(dim=-1) <= 0.5) & ((emg[:, None] - om[None]).abs() <= 0.5)  # fmt: skip
        hits = torch.zeros(len(el), o["num_catalogs"], dtype=torch.bool)
        ii, jj = torch.nonzero(close, as_tuple=True)
        hits[ii, oc[jj]] = True
        pers = hits.sum(1).float() / len(oth) >= 0.5
        a, b = ev.match(cat_full["kept"], cat_full["kept_mag"], el, emg)
        sel = ins & pers
        loc = el[sel]
        if offset != (0.0, 0.0):
            loc = torch.stack(
                [(loc[:, 0] + offset[0]) % H, (loc[:, 1] + offset[1]) % W], 1
            )
            matched = torch.zeros(len(loc), dtype=torch.bool)
        else:
            matched = b[sel]
        mg = emg[sel]
        dk = (loc[:, None] - cat_full["kept"][None]).norm(dim=-1)
        at = dk <= 0.5
        ok_mag = (mg[:, None] - cat_full["kept_mag"][None]).abs() <= 0.5
        cls = torch.full((len(loc),), 7)
        cls[nearest(loc, cat_full["faint"]) <= 1.5] = 6
        cls[nearest(loc, cat_full["lost"]) <= 1.0] = 5
        cls[nearest(loc, cat_full["faint"]) <= 0.5] = 4
        cls[(dk <= 1.5).any(1)] = 3
        cls[(at & ok_mag).any(1)] = 2
        cls[at.any(1) & ~(at & ok_mag).any(1)] = 1
        cls[matched] = 0
        rows.append(torch.cat([loc, mg[:, None], cls[:, None].float(), torch.full((len(loc), 1), 1.0 / refs)], 1))  # fmt: skip
    return torch.cat(rows)


def truth():
    from messier_shared import regions as rg
    from scipy import ndimage

    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(4)
    T = {}  # (kind, region, shifted) -> [blocks, classes] expected sources per catalog
    for reg, i, off, rect in db.chunks():
        n = db.name(reg, i)
        ds, dreal = dataset(n), dataset(f"new_real_{reg}")
        cf = full_catalog(ds)
        runs = dict(semi=run_of(n), real=db.window(dict(run_of(f"new_real_{reg}"), true_locs=torch.zeros(0, 2), valid=dreal["valid"]), off))  # fmt: skip
        for kind, o in runs.items():
            for shifted, offv in ((False, (0.0, 0.0)), (True, (11.0, -7.0))):
                r = persistent(o, cf, ds["valid"], (SIZE, SIZE), offv)
                b = (r[:, 0] // BLOCK).long() * 2 + (r[:, 1] // BLOCK).long()
                tab = torch.zeros(4, len(CLASSES), dtype=torch.float64)
                tab.index_put_((b, r[:, 3].long()), r[:, 4].double(), accumulate=True)
                T.setdefault((kind, reg, shifted), []).append(tab)
        print(f"{n}: done", flush=True)
    T = {k: torch.cat(v).numpy() for k, v in T.items()}
    torch.save(T, os.path.join(OUT, "truth.pt"))
    lines = ["Persistent posterior sources (present within 0.5 px and 0.5 mag in at least half of 200 other catalogs), expected number per catalog and 64 x 64 chunk, by what the Hubble catalog has at their position. 'chance' = the same sources shifted by (11, -7) px: what alignment with the catalog by accident gives. Standard errors over 32 px blocks; real - semi is paired.", ""]  # fmt: skip
    for reg, nch in (("dense", 5), ("sparse", 4)):
        lines += [f"**{reg}** ({nch} chunks)", "", "| class | real | semi-synthetic | real - semi | chance (real, shifted) |", "|---|---|---|---|---|"]  # fmt: skip
        R, S_, C = (
            T[("real", reg, False)],
            T[("semi", reg, False)],
            T[("real", reg, True)],
        )
        nb = len(R)
        idx = np.random.default_rng(0).integers(0, nb, (2000, nb))
        unm_r, unm_s, unm_c = R[:, 1:].sum(1), S_[:, 1:].sum(1), C[:, 1:].sum(1)
        for name, r_, s_, c_ in [(CLASSES[k], R[:, k], S_[:, k], C[:, k]) for k in range(len(CLASSES))] + [("all unmatched", unm_r, unm_s, unm_c)]:  # fmt: skip
            f = lambda v: f"{v.sum() / nch:.2f} ({v[idx].sum(1).std() / nch:.2f})"  # noqa: E731
            dd = r_ - s_
            e, se = dd.sum() / nch, dd[idx].sum(1).std() / nch
            if name == "all unmatched":
                chance = "1.00"
            else:
                chance = f"{c_.sum() / max(C[:, 1:].sum(), 1e-9):.2f} of unmatched" if name != "matched" else ""  # fmt: skip
            lines.append(f"| {name} | {f(r_)} | {f(s_)} | {e:+.2f} ({se:.2f}){'*' if abs(e) > 2 * se else ''} | {chance} |")  # fmt: skip
        lines.append("")
    # --- the catalog over the regions
    from messier_shared import photometry as ph

    c = ph.hubble_full()
    both = (c["V"] < 99) & (c["I"] < 99)
    fp = rg.footprint()
    dist_edge = ndimage.distance_transform_edt(fp)
    lines += ["Hubble catalog over the development regions:", "", "| region | raw entries | missing V or I | fraction missing | pixels to the edge of the catalog's footprint (min) | entries per 16 px strip along the long axis: min / median |", "|---|---|---|---|---|---|"]  # fmt: skip
    for reg, (r0, r1, c0, c1) in rd.REGIONS.items():
        ins = (c["locs"][:, 0] >= r0) & (c["locs"][:, 0] < r1) & (c["locs"][:, 1] >= c0) & (c["locs"][:, 1] < c1)  # fmt: skip
        long_rows = (r1 - r0) >= (c1 - c0)
        pos = (c["locs"][ins, 0] - r0) if long_rows else (c["locs"][ins, 1] - c0)
        strips = np.bincount((pos // 16).astype(int), minlength=((r1 - r0) if long_rows else (c1 - c0)) // 16)  # fmt: skip
        lines.append(f"| {reg} | {int(ins.sum())} | {int((ins & ~both).sum())} | {(ins & ~both).sum() / ins.sum():.4f} | {dist_edge[r0:r1, c0:c1].min():.0f} | {strips.min()} / {np.median(strips):.0f} |")  # fmt: skip
    text = "\n".join(lines)
    print(text)
    open(os.path.join(OUT, "truth.md"), "w").write(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["corr", "where", "where-report", "psf", "truth"])
    args = ap.parse_args()
    {
        "corr": corr,
        "where": where,
        "where-report": where_report,
        "psf": psf,
        "truth": truth,
    }[args.what]()


if __name__ == "__main__":
    main()
