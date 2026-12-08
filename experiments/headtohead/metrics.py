#!/usr/bin/env python
"""Detection metrics against the true catalogs (synthetic truth, Hubble).

Uses smcdet.metrics.match_catalogs, the matching code behind the manuscript's
figures: for each image, 200 posterior catalogs drawn at random; an inferred
star matches a true star if their locations differ by < 0.5 px and their
magnitudes by < 0.5 (Hungarian assignment); counts are bucketed by magnitude.

Both catalogs contain the *detectable* stars: inside the 16x16 image with flux
above the detection threshold (r < 24.0). The samplers' saved detections are
already restricted this way; Source Extractor's are used as they are.

Each SMC posterior is seed 0 of its (method, image) for synthetic images and
all seeds pooled for real regions. Results are cached in
results/metrics/<kind>_<method>.pt (methods with "/" use "_").

Usage: metrics.py [--overwrite]
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from common import load_config, load_params  # noqa: E402

from smcdet.metrics import match_catalogs  # noqa: E402

MAG_BINS = torch.arange(18.0, 24.5, 1.0)  # bucket i: (bins[i-1], bins[i]]
NUM_CATALOGS = 200
LOCS_TOL = 0.5
MAGS_TOL = 0.5
METHODS = ["R", "D", "Cw0", "Cw2", "Cw4", "legacy/C4", "legacy/C8", "SEP"]
# Real regions excluded from the Hubble comparison, by the M71 case study's rule
# (no star brighter than r = 14, saturated in SDSS, within 8 px): region 9 has an
# r = 13.3 star (~4800 nmgy, above the flux prior's upper bound of 1805 nmgy).
# It stays in the comparison with the reference, which targets the same model.
REAL_EXCLUDE = (9,)


def load_run(cfg, method, image, seeds=(0,)):
    """One run, or several seeds' runs pooled into one particle set."""
    runs = []
    for s in seeds:
        f = os.path.join(cfg.paths.results, method, f"{image}_seed{s}.pt")
        if not os.path.exists(f):
            return None
        runs.append(torch.load(f))
    if len(runs) == 1:
        return runs[0]
    parts, off = [], 0
    for r in runs:
        parts.append(r["particle"].long() + off)
        off += r["num_particles"]
    return dict(
        particle=torch.cat(parts),
        locs=torch.cat([r["locs"] for r in runs]),
        fluxes=torch.cat([r["fluxes"] for r in runs]),
        num_particles=off,
    )


def run_to_padded(run):
    """Detections of all particles -> counts [N], locs [N, K, 2], fluxes [N, K]."""
    N = run["num_particles"]
    p = run["particle"].long()
    counts = torch.bincount(p, minlength=N)
    K = max(int(counts.max()) if len(p) else 0, 1)
    order = torch.argsort(p, stable=True)
    p, locs, fluxes = p[order], run["locs"][order], run["fluxes"][order]
    start = torch.cumsum(counts, 0) - counts
    slot = torch.arange(len(p)) - start[p]
    L = torch.zeros(N, K, 2)
    F = torch.zeros(N, K)
    L[p, slot] = locs.float()
    F[p, slot] = fluxes.float()
    return counts.float(), L, F


def truths(cfg, params, kind):
    """Per image: (locs [k, 2], fluxes [k]) of the detectable true stars."""
    rd = cfg.layout.region_dim
    thr = params["flux_detection_threshold"]
    out = []
    if kind == "synth":
        syn = torch.load(os.path.join(cfg.paths.data, "synthetic.pt"))
        for lc, f in zip(syn["true_locs"], syn["true_fluxes"]):
            m = ((lc > 0) & (lc < rd)).all(-1) & (f > thr)
            out.append((lc[m].float(), f[m].float()))
    else:
        t = torch.load(os.path.join(cfg.paths.data, "real_truth.pt"))
        for lc, f in zip(t["locs"], t["fluxes"]):
            m = ((lc > 0) & (lc < rd)).all(-1) & (f > thr)
            out.append((lc[m].float(), f[m].float()))
    return out


def pad_truth(tr):
    K = max([len(f) for _, f in tr] + [1])
    counts = torch.tensor([len(f) for _, f in tr]).float()
    locs = torch.zeros(len(tr), K, 2)
    fluxes = torch.zeros(len(tr), K)
    for i, (lc, f) in enumerate(tr):
        locs[i, : len(f)] = lc
        fluxes[i, : len(f)] = f
    return counts, locs, fluxes


def image_indices(cfg, kind):
    if kind == "real":
        return [i for i in range(cfg.regions.num_real) if i not in REAL_EXCLUDE]
    return list(range(cfg.synthetic.num_images))


def image_names(cfg, kind):
    return [f"{kind}{i}" for i in image_indices(cfg, kind)]


def compute(cfg, params, kind, method, bins=MAG_BINS):
    names = image_names(cfg, kind)
    # real regions: all seeds pooled (synthetic images have seed 0 only)
    seeds = tuple(cfg.seeds) if kind == "real" and method != "SEP" else (0,)
    runs = [load_run(cfg, method, n, seeds) for n in names]
    if any(r is None for r in runs):
        return None
    tr = truths(cfg, params, kind)
    tc, tl, tf = pad_truth([tr[i] for i in image_indices(cfg, kind)])
    padded = [run_to_padded(r) for r in runs]
    N = padded[0][0].shape[0]
    assert all(p[0].shape[0] == N for p in padded)
    K = max(p[1].shape[1] for p in padded)
    ec = torch.stack([p[0] for p in padded])
    el = torch.zeros(len(runs), N, K, 2)
    ef = torch.zeros(len(runs), N, K)
    for i, (_, L, F) in enumerate(padded):
        el[i, :, : L.shape[1]] = L
        ef[i, :, : F.shape[1]] = F
    torch.manual_seed(0)
    num = NUM_CATALOGS if N > 1 else 1
    tt, tm, et, em = match_catalogs(
        tc, tl, tf, ec, el, ef, num, LOCS_TOL, MAGS_TOL, bins
    )
    return dict(
        true_total=tt,
        true_matches=tm,
        est_total=et,
        est_matches=em,
        bins=bins,
        images=names,
    )


def cache_path(cfg, kind, method):
    d = os.path.join(cfg.paths.results, "metrics")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{kind}_{method.replace('/', '_')}.pt")


def get(cfg, params, kind, method, overwrite=False):
    f = cache_path(cfg, kind, method)
    if os.path.exists(f) and not overwrite:
        return torch.load(f)
    res = compute(cfg, params, kind, method)
    if res is not None:
        torch.save(res, f)
    return res


def main():
    overwrite = "--overwrite" in sys.argv
    cfg = load_config()
    params = load_params(cfg)
    for kind in ("synth", "real"):
        for m in METHODS:
            res = get(cfg, params, kind, m, overwrite)
            if res is None:
                print(f"{kind} {m}: missing runs")
                continue
            tt, tm = res["true_total"].sum(0), res["true_matches"].sum(0)
            et, em = res["est_total"].sum(0), res["est_matches"].sum(0)
            recall = (tm.sum(-1) / tt.sum(-1)).mean().item()
            precision = (em.sum(-1) / et.sum(-1).clamp(min=1)).mean().item()
            print(
                f"{kind:5s} {m:10s} true stars {int(tt[0].sum())}, "
                f"recall {recall:.3f}, precision {precision:.3f}"
            )


if __name__ == "__main__":
    main()
