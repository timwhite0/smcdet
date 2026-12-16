"""Padding study: tile size, image padding (ipad) and latent padding (lpad).

Nine configurations (study.CONFIGS["P_t<tile>_i<ipad>_l<lpad>"]) and the
current one (C4_fw) on the same new-model synthetic images, same sampler
seed. ipad is the same in every direction; lpad is measured from the
outermost pixel a tile uses and applies at tile boundaries and at the image
edge alike.

    python padding_study.py score CONFIG [CONFIG ...]   per-image metrics (cached),
                                                        manuscript figures, maps
    python padding_study.py table                       comparison table and figure

Slot study (--study slots): four of the tile-16 configurations with half the
slots (study.CONFIGS["S40_t16_i<ipad>_l<lpad>"], 40 per 16x16 core) on twelve
new images drawn from the 40-slot prior (s40_syn_<k>; the slot prior reaches
12 pixels beyond the image). Same measures and figures; the table also sets
each configuration next to its 80-slot result from the padding study, which
is on different images (unpaired).

Final evaluation (--study final): the chosen configuration (study.OFFICIAL) on
32 held-out images from its prior (study.SYNTHETIC_<k>, final_eval.py). `watch` scores each run as it finishes and redraws the manuscript
figures (results/figures/<SYNTHETIC>/ms_<config>_*.png, a detection map per
image) and results/analysis/<SYNTHETIC>/status.md, until every image is in.

All region measures use 8x8 regions (the only size inside one tile for both
tile sizes). Standard errors are bootstrap over images, with the same
resampled images for every configuration, so differences are paired.

Selection rule (fixed before the runs):
  1. keep configurations whose count bias per 8x8 region is within 2 standard
     errors of 0 both at the image edge and away from it;
  2. among those, drop any whose 90% coverage (count or flux) is worse than
     the best by more than 2 paired standard errors;
  3. of the rest, the cheapest by runtime.
"""

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from messier_shared import cluster  # noqa: E402
from messier_shared import evaluate as ev  # noqa: E402
from messier_shared import score_runs as me  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402
from messier_shared.study import FIRST_OFFICIAL, OFFICIAL, SYNTHETIC  # noqa: E402

HERE = cluster.root()  # the cluster's folder (run from it, or set SMCDET_CLUSTER)
RUNS = os.path.join(HERE, "results", "runs")
STUDY = "padding"
PREFIX = "new_syn"  # datasets PREFIX_<k>
OUT = os.path.join(HERE, "results", "analysis", "padding")
FIGS = os.path.join(HERE, "results", "figures", "padding")
CONFIGS = [
    "P_t8_i0_l4",
    "P_t8_i0_l8",
    "P_t8_i4_l4",
    "P_t16_i0_l4",
    "P_t16_i0_l8",
    "P_t16_i0_l12",
    "P_t16_i4_l4",
    "P_t16_i4_l8",
    "P_t16_i4_l12",
]
CURRENT = "C4_fw"  # ipad 4 (8 toward sampled tiles), lpad 8, 4 at the image edge
REFERENCE = "P_t16_i4_l8"
IMAGES = list(range(12))
MAPS = (0, 1)
MAG_LO, MAG_HI = 19.0, 23.0
# matching by magnitude: groups of evaluate.MATCH_EDGES bins
MATCH_GROUPS = (("< 20", 13.0, 20.0), ("20-22", 20.0, 22.0), ("22-24", 22.0, 24.0))
SLOT_CONFIGS = ["S40_t16_i0_l8", "S40_t16_i4_l4", "S40_t16_i4_l8", "S40_t16_i4_l12"]
# image padding and sweeps at 50 x 50 with one history per group; the labels
# of the manuscript figure
SETTINGS = {
    "S40H_t16_i0_l8_k50m50": "image padding 0, 10 sweeps",
    "S40H_t16_i0_l8_k50m50_s20": "image padding 0, 20 sweeps",
    "S40H_t16_i4_l8_k50m50": "image padding 4, 10 sweeps",
    "S40H_t16_i4_l8_k50m50_s20": "image padding 4, 20 sweeps",
}


def use(study):
    """Select the study: its configurations, datasets and output folders."""
    global STUDY, PREFIX, OUT, FIGS, CONFIGS, CURRENT, REFERENCE
    if study == "slots":
        STUDY, PREFIX = "slots", "s40_syn"
        OUT = os.path.join(HERE, "results", "analysis", "slots")
        FIGS = os.path.join(HERE, "results", "figures", "slots")
        CONFIGS, CURRENT, REFERENCE = SLOT_CONFIGS, None, "S40_t16_i4_l8"
    if study == "final":
        global IMAGES, MAPS
        STUDY, PREFIX = "final", SYNTHETIC
        OUT = os.path.join(HERE, "results", "analysis", SYNTHETIC)
        FIGS = os.path.join(HERE, "results", "figures", SYNTHETIC)
        CONFIGS, CURRENT, REFERENCE = [OFFICIAL], None, OFFICIAL
        IMAGES = list(range(32))
        MAPS = tuple(IMAGES)
    if study == "settings":
        # scored under --study final; this study only tabulates and draws
        STUDY, PREFIX = "settings", "final_syn"
        OUT = os.path.join(HERE, "results", "analysis", "final")
        FIGS = os.path.join(HERE, "results", "figures", "final_syn")
        CONFIGS, CURRENT, REFERENCE = list(SETTINGS), None, FIRST_OFFICIAL
        IMAGES = list(range(32))
        MAPS = ()


def label(c):
    if c == CURRENT:
        return "current (16; 4/8; 8, edge 4)"
    if STUDY == "settings":
        return SETTINGS[c]
    kind, t, i, lp, *rest = c.split("_")
    slots = ", 40 slots" if kind.startswith("S40") else ""
    extra = "".join(", " + r for r in rest)  # e.g. k50m50, s20
    return f"tile {t[1:]}, ipad {i[1:]}, lpad {lp[1:]}{slots}{extra}"


def load(config, k):
    path = os.path.join(RUNS, f"{PREFIX}_{k}_{config}_s0.pt")
    if not os.path.exists(path):
        return None
    o = torch.load(path, map_location="cpu", weights_only=False)
    d = torch.load(os.path.join(rd.OUT, f"{PREFIX}_{k}.pt"), map_location="cpu", weights_only=False)  # fmt: skip
    o = me.with_truth(o, d, "law")
    o["index"] = k
    return o


def scalars(o, m):
    """Per-image numerators and denominators of every compared measure."""
    shape = o["shape"]
    P = o["num_catalogs"]
    a, i = m["count8_all_bias"].double(), m["count8_interior_bias"].double()
    n_all, n_int = len(a), len(i)
    out = dict(
        bias_edge=((a.sum() - i.sum()).item(), n_all - n_int),
        bias_interior=(i.sum().item(), n_int),
        bias_all=(a.sum().item(), n_all),
    )
    for q in ("count", "flux"):
        u = m[f"{q}8_all_pit"]
        out[f"{q}_cov90"] = (float(((u >= 0.05) & (u <= 0.95)).sum()), len(u))
        u = m[f"{q}8_interior_pit"]
        out[f"{q}_cov90_interior"] = (float(((u >= 0.05) & (u <= 0.95)).sum()), len(u))
    ins, tin = ev.inside(o["locs"], shape), ev.inside(o["true_locs"], shape)
    em, tm = ev.mags(o["fluxes"]), ev.mags(o["true_fluxes"])
    out["count_ratio"] = (
        float((ins & (em >= MAG_LO) & (em < MAG_HI)).sum()) / P,
        float((tin & (tm >= MAG_LO) & (tm < MAG_HI)).sum()),
    )
    be, bt = m["boundary_all_est"], m["boundary_all_true"]
    out["boundary_near"] = (be[:3].sum().item(), bt[:3].sum().item())  # < 2 px
    out["boundary_far"] = (be[3:].sum().item(), bt[3:].sum().item())
    out["precision"] = (m["match_em"].sum().item(), m["match_et"].sum().item())
    out["recall"] = (m["match_tm"].sum().item(), m["match_tt"].sum().item())
    out["seconds"] = (o["seconds"], 1.0)
    out["memory"] = (o["peak_memory_gb"], 1.0)
    out["iters"] = (float(m["iters"]), 1.0)
    out["cap_hit"] = (float(m["cap_hit"]), 1.0)
    return out


def score(config, redraw=True):
    """Score the finished runs that are not in the cache yet; with redraw
    False the summary and figures are only redone if a run was added."""
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    cache = os.path.join(OUT, f"metrics_{config}.pt")
    done = torch.load(cache, weights_only=False) if os.path.exists(cache) else {}
    before = len(done)
    for k in IMAGES:
        if k in done:
            continue
        o = load(config, k)
        if o is None:
            continue
        gen = torch.Generator().manual_seed(1000 + k)  # same for every configuration
        m = ev.image_metrics(o, gen)
        done[k] = dict(metrics=m, scalars=scalars(o, m))
        if k in MAPS:
            ev.detection_map(o, os.path.join(FIGS, f"map_{config}_{PREFIX}_{k}.png"))
        torch.save(done, cache + ".tmp")
        os.replace(cache + ".tmp", cache)
    if done and (redraw or len(done) > before):
        gen = torch.Generator().manual_seed(0)
        S = ev.summarize([done[k]["metrics"] for k in sorted(done)], gen)
        torch.save(S, os.path.join(OUT, f"summary_{config}.pt"))
        ev.manuscript_figures(S, os.path.join(FIGS, f"ms_{config}"), size=8)
        print(f"=== {label(config)}: {len(done)} images")
        ev.report(config, S)
    return done


def watch(config, interval=30.0, once=False):
    """Score runs as they finish; after each new one redraw the figures and
    rewrite status.md (the table of the images scored so far)."""
    import shutil
    import time

    n = -1
    while True:
        done = score(config, redraw=False)
        if len(done) > n and done:
            n = len(done)
            table(figure=False)
            status = os.path.join(OUT, "status.md")
            shutil.copyfile(os.path.join(OUT, f"table_{n}.md"), status + ".tmp")
            with open(status + ".tmp", "a") as f:
                f.write(f"\n{n} of {len(IMAGES)} images scored: {sorted(done)}; updated {time.strftime('%H:%M:%S')}\n")  # fmt: skip
            os.replace(status + ".tmp", status)
            print(f"--- {n} of {len(IMAGES)} images scored at {time.strftime('%H:%M:%S')}", flush=True)  # fmt: skip
        if once or n >= len(IMAGES):
            return done
        time.sleep(interval)


def table(figure=True, paper=None):
    """paper: a path; the comparison figure is then drawn for the manuscript
    (no title, the study's configurations only, padding spelled out)."""
    per = {}
    every = ([CURRENT] if CURRENT else []) + CONFIGS
    for c in every:
        p = os.path.join(OUT, f"metrics_{c}.pt")
        if os.path.exists(p):
            per[c] = torch.load(p, weights_only=False)
    names = [c for c in every if c in per]
    images = sorted(set.intersection(*[set(per[c]) for c in names]))
    n = len(images)
    gen = torch.Generator().manual_seed(0)
    idx = torch.randint(n, (2000, n), generator=gen)  # shared: paired differences

    def pairs(entry, key):
        """(numerator, denominator) of a measure for one image."""
        if key.startswith(("recall ", "precision ")):
            kind, group = key.split(" ", 1)
            lo, hi = next((a, b) for g, a, b in MATCH_GROUPS if g == group)
            e = ev.MATCH_EDGES
            sel = [j for j in range(len(e) - 1) if e[j] >= lo and e[j + 1] <= hi]
            m = entry["metrics"]
            a, b = ("match_tm", "match_tt") if kind == "recall" else ("match_em", "match_et")  # fmt: skip
            assert len(m[a]) == len(e) - 1
            return m[a][sel].sum().item(), m[b][sel].sum().item()
        return entry["scalars"][key]

    def boot_of(entries, key, index):
        v = torch.tensor([pairs(x, key) for x in entries], dtype=torch.float64)
        num, den = v[:, 0], v[:, 1]
        return (num.sum() / den.sum()).item(), num[index].sum(1) / den[index].sum(1)

    def boot(c, key):
        return boot_of([per[c][k] for k in images], key, idx)

    def diff(c, a, b):  # precision - recall
        ea, ba = boot(c, a)
        eb, bb = boot(c, b)
        return ea - eb, ba - bb

    keys = ["bias_edge", "bias_interior", "bias_all", "count_cov90", "flux_cov90", "count_cov90_interior", "flux_cov90_interior", "count_ratio", "boundary_near", "boundary_far", "seconds", "memory", "iters", "cap_hit"]  # fmt: skip
    match_keys = [f"{kind} {g}" for kind in ("recall", "precision") for g, _, _ in MATCH_GROUPS]  # fmt: skip
    keys += match_keys
    R = {c: {k: boot(c, k) for k in keys} for c in names}
    for c in names:
        R[c]["prec_minus_rec"] = diff(c, "precision", "recall")
    keys.append("prec_minus_rec")

    def es(c, k):
        e, b = R[c][k]
        return e, b.std().item()

    def paired(c, ref, k):
        return R[c][k][0] - R[ref][k][0], (R[c][k][1] - R[ref][k][1]).std().item()

    # --- selection rule
    cand = [c for c in names if c != CURRENT]
    title = {"padding": "Padding study", "slots": "Slot study (40 slots per 16x16 core, images from the 40-slot prior)", "final": "Final evaluation (held-out images from the prior)", "settings": "Image padding and sweeps at 50 x 50 (held-out images from the 40-slot prior)"}[STUDY]  # fmt: skip
    step1 = [c for c in cand if all(abs(es(c, k)[0]) <= 2 * es(c, k)[1] for k in ("bias_edge", "bias_interior"))]  # fmt: skip
    step2 = []
    for c in step1:
        ok = True
        for k in ("count_cov90", "flux_cov90"):
            best = max(step1, key=lambda x: R[x][k][0])
            d, se = paired(c, best, k)
            ok &= d >= -2 * se
        if ok:
            step2.append(c)
    pick = min(step2, key=lambda c: R[c]["seconds"][0]) if step2 else None

    def f(c, k, digits=3):
        e, s = es(c, k)
        return f"{e:+.{digits}f} ({s:.{digits}f})" if k.startswith("bias") or k == "prec_minus_rec" else f"{e:.{digits}f} ({s:.{digits}f})"  # fmt: skip

    cols = [("bias_edge", "count bias, edge"), ("bias_interior", "count bias, interior"), ("count_cov90", "count cov90"), ("flux_cov90", "flux cov90"), ("count_ratio", "count ratio 19-23"), ("boundary_near", "post/true <2px of tile bdry"), ("boundary_far", "post/true >=2px"), ("prec_minus_rec", "prec - rec")]  # fmt: skip
    lines = [
        f"{title}: {n} images ({images}); standard errors over images in brackets",
        "",
    ]
    lines.append(
        "| configuration | "
        + " | ".join(h for _, h in cols)
        + " | seconds | peak GB | max tempering steps | step 1 | step 2 |"
    )
    lines.append("|" + "---|" * (len(cols) + 6))
    for c in names:
        s1 = "" if c == CURRENT else ("pass" if c in step1 else "fail")
        s2 = "" if c not in step1 else ("pass" if c in step2 else "fail")
        lines.append(
            f"| {label(c)} | "
            + " | ".join(f(c, k) for k, _ in cols)
            + f" | {R[c]['seconds'][0]:.0f} | {R[c]['memory'][0]:.1f} | {R[c]['iters'][0]:.0f} | {s1} | {s2} |"
        )
    lines += [
        "",
        f"Paired differences from {label(REFERENCE)} (difference, paired standard error):",
        "",
    ]
    lines.append("| configuration | " + " | ".join(h for _, h in cols) + " |")
    lines.append("|" + "---|" * (len(cols) + 1))
    if REFERENCE in R:
        for c in names:
            if c != REFERENCE:
                lines.append(
                    f"| {label(c)} | "
                    + " | ".join(
                        "{:+.3f} ({:.3f})".format(*paired(c, REFERENCE, k))
                        for k, _ in cols
                    )
                    + " |"
                )
    lines += ["", "Matching by magnitude (pooled over images):", ""]
    lines.append("| configuration | " + " | ".join(match_keys) + " |")
    lines.append("|" + "---|" * (len(match_keys) + 1))
    for c in names:
        lines.append(f"| {label(c)} | " + " | ".join(f(c, k) for k in match_keys) + " |")  # fmt: skip
    if STUDY == "slots":
        # each configuration next to its 80-slot result (padding study,
        # different images: the standard error of a difference is unpaired)
        pad_out = os.path.join(HERE, "results", "analysis", "padding")
        cmp_keys = [k for k, _ in cols] + match_keys + ["seconds", "iters", "cap_hit"]
        lines += ["", "40 slots minus 80 slots (padding study, different images; unpaired standard error; * = beyond 2 standard errors):", ""]  # fmt: skip
        lines.append("| configuration | " + " | ".join(dict(cols).get(k, k) for k in cmp_keys) + " |")  # fmt: skip
        lines.append("|" + "---|" * (len(cmp_keys) + 1))
        slot_cmp = {}
        for c in names:
            old = torch.load(os.path.join(pad_out, f"metrics_{c.replace('S40', 'P')}.pt"), weights_only=False)  # fmt: skip
            ents = [old[k] for k in sorted(old)]
            oidx = torch.randint(len(ents), (2000, len(ents)), generator=torch.Generator().manual_seed(1))  # fmt: skip
            cells = []
            slot_cmp[c] = {}
            for k in cmp_keys:
                if k == "prec_minus_rec":
                    ep, bp = boot_of(ents, "precision", oidx)
                    er, br = boot_of(ents, "recall", oidx)
                    e0, b0 = ep - er, bp - br
                else:
                    e0, b0 = boot_of(ents, k, oidx)
                e1, s1 = es(c, k)
                d, se = e1 - e0, (s1**2 + b0.std().item() ** 2) ** 0.5
                slot_cmp[c][k] = (e1, e0, d, se)
                if k == "seconds":
                    cells.append(f"{e1:.0f} vs {e0:.0f} ({e1 / e0:.2f}x)")
                elif k in ("iters", "cap_hit"):
                    cells.append(f"{e1:.4g} vs {e0:.4g}")
                else:
                    cells.append(f"{d:+.3f} ({se:.3f}){'*' if abs(d) > 2 * se else ''}")
            lines.append(f"| {label(c)} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Selection rule: step 1 keeps {[label(c) for c in step1]}; step 2 keeps {[label(c) for c in step2]}; cheapest: {label(pick) if pick else None}",
        f"largest cap-hit rate: {max(R[c]['cap_hit'][0] for c in names):.4f} (mean over images of the per-image maximum)",
    ]
    text = "\n".join(lines)
    print(text)
    os.makedirs(OUT, exist_ok=True)
    stem = "settings_table" if STUDY == "settings" else "table"
    open(os.path.join(OUT, f"{stem}_{n}.md"), "w").write(text + "\n")
    extra = {"vs_80_slots": slot_cmp} if STUDY == "slots" else {}
    json.dump({c: {k: es(c, k) for k in keys} for c in names} | {"images": images, "step1": step1, "step2": step2, "pick": pick} | extra, open(os.path.join(OUT, f"{stem}_{n}.json"), "w"), indent=1)  # fmt: skip

    if not figure:
        return
    # --- comparison figure: one row per configuration, one panel per measure
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("bias_edge", "count bias per 8x8 region\nat the image edge", 0.0), ("bias_interior", "count bias per 8x8 region\naway from the image edge", 0.0), ("count_cov90", "coverage of 90% intervals\nsource count", 0.9), ("flux_cov90", "coverage of 90% intervals\ntotal flux", 0.9), ("count_ratio", "posterior / true sources\nmagnitude 19-23", 1.0), ("prec_minus_rec", "precision - recall", 0.0), ("seconds", "seconds per image", None)]  # fmt: skip
    if paper:
        names = [c for c in names if c != CURRENT]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.75 * len(panels), 0.42 * len(names) + 1.9), sharey=True)  # fmt: skip
    ys = list(range(len(names)))[::-1]
    for ax, (k, title, ref) in zip(axes, panels):
        ev._style(ax)
        v = [es(c, k) for c in names]
        err = None if k == "seconds" else [2 * s for _, s in v]
        ax.errorbar([e for e, _ in v], ys, xerr=err, fmt="o", color=ev.ACCENT, ms=5, lw=1.5, capsize=2)  # fmt: skip
        if ref is not None:
            ax.axvline(ref, color="#33363d", lw=1, ls="--")
        ax.set_title(title, fontsize=9, color="#33363d")
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    axes[0].set_yticks(ys, [label(c).replace("ipad", "image padding").replace("lpad", "latent padding") if paper else label(c) for c in names], fontsize=9)  # fmt: skip
    if paper:
        fig.tight_layout()
        fig.savefig(paper, dpi=170)
        return
    fig.suptitle(f"{title}: {n} new-model synthetic images, 64x64 (error bars: 2 standard errors over images)", fontsize=10)  # fmt: skip
    fig.tight_layout()
    os.makedirs(FIGS, exist_ok=True)
    fig.savefig(os.path.join(FIGS, f"{STUDY}_comparison_{n}.png"), dpi=170)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["score", "table", "watch"])
    ap.add_argument("configs", nargs="*")
    ap.add_argument(
        "--study", choices=["padding", "slots", "final", "settings"], default="padding"
    )
    args = ap.parse_args()
    use(args.study)
    torch.set_num_threads(4)
    if args.what == "score":
        for c in args.configs or ([CURRENT] if CURRENT else []) + CONFIGS:
            score(c)
    elif args.what == "watch":
        watch((args.configs or CONFIGS)[0])
    else:
        table()


if __name__ == "__main__":
    main()
