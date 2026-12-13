#!/usr/bin/env python
"""Benchmark for the development regions: what does the sampler score against
the Hubble truth when its model is exactly right?

Nine 64 x 64 chunks (five of the dense region, four of the sparse one; fixed
by geometry, aligned with the tiles and colors of the full-region runs) are
simulated from the corrected catalog under the sampler's own pixel model
(every unsaturated catalog star, also those fainter than the prior's limit;
light beyond the PSF patch; the model's noise; the frame's sky and flags) and
prepared exactly like a real image.

    dev_benchmark.py build                    datasets bench_<region>_<i>
    dev_benchmark.py check                    simulated pixels against the model
    dev_benchmark.py launch --gpus G [G ...]  run_sampler.py on the chunks
    dev_benchmark.py score                    benchmark (truth: the catalog the
                                              image was drawn from, and the one
                                              with the conversion's error added)
                                              and the real full-region runs on
                                              the same windows

The simulation uses data/pixel_model.pkl, the model the sampler assumes, not
the frozen copy the earlier attribution worlds were drawn from
(pixel_model_world.pkl, an earlier fit that differs slightly): build_new is
called with regions_data.world_model replaced.

Standard errors resample 32 x 32 blocks (four per chunk), as real_eval.py.

Diagnostic of the overcount on the sparse chunks (two factors, four arms; the
same chunks, noise draw and sampler seed in every arm, so arms are paired):

    arm A  bench_sparse_<i>    every catalog star; the fitted prior density
    arm B  benchB_sparse_<i>   stars below the prior's flux limit left out
    arm C  benchC_sparse_<i>   prior density of the sparse region's catalog
    arm D  benchD_sparse_<i>   both

    dev_benchmark.py diag-build | diag-check | diag-launch --gpus G ... | diag-score
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from messier_shared import cluster  # noqa: E402
from messier_shared import evaluate as ev  # noqa: E402
from messier_shared import score_runs as me  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402

HERE = cluster.root()  # the cluster's folder (run from it, or set SMCDET_CLUSTER)
SHARED = os.path.dirname(os.path.abspath(__file__))
from messier_shared.study import OFFICIAL as CONFIG  # noqa: E402

SIZE, SIM_SEED = 64, 1
# offsets (row, col) of the chunks within each region: multiples of 32, so
# tiles and checkerboard colors coincide with the full-region run's
OFFSETS = getattr(
    cluster.field(),
    "BENCH_OFFSETS",  # M71's windows are 320 x 112 and 80 x 272:
    dict(
        dense=[(64 * i, 32) for i in range(5)], sparse=[(0, 64 * j) for j in range(4)]
    ),
)
OUT = os.path.join(HERE, "results", "analysis", "benchmark")
FIGS = os.path.join(HERE, "results", "figures", "benchmark")


def chunks():
    for reg, offs in OFFSETS.items():
        r0, r1, c0, c1 = rd.REGIONS[reg]
        for i, (a, b) in enumerate(offs):
            rect = (r0 + a, r0 + a + SIZE, c0 + b, c0 + b + SIZE)
            assert rect[1] <= r1 and rect[3] <= c1 and a % 32 == 0 and b % 32 == 0
            yield reg, i, (a, b), rect


def name(reg, i):
    return f"bench_{reg}_{i}"


def load_data(n):
    return torch.load(os.path.join(rd.OUT, f"{n}.pt"), map_location="cpu", weights_only=False)  # fmt: skip


def build():
    rd.world_model = rd.pixel_model  # simulate from the model the sampler assumes
    for reg, i, off, rect in chunks():
        if os.path.exists(os.path.join(rd.OUT, f"{name(reg, i)}.pt")):
            raise SystemExit(f"{name(reg, i)} exists; not overwriting")
        d = rd.build_new(name(reg, i), rect, world="on", seed=SIM_SEED)
        real = load_data(f"new_real_{reg}")
        a, b = off
        same = torch.equal(d["valid"], real["valid"][a : a + SIZE, b : b + SIZE])
        t = d["truths"]["law"]
        keep = rd.truth_keep(d, t)
        ins = ((t["locs"] >= 0) & (t["locs"] < SIZE)).all(1)
        print(f"{name(reg, i)}: rect {rect}, valid {d['valid'].float().mean():.3f} (mask equal to the real region's: {same}), catalog stars inside {int(ins.sum())}, of them above the prior's limit {int((ins & keep).sum())}, background {d['params_override']['background']:.1f} (real region {real['params_override']['background']:.1f})", flush=True)  # fmt: skip


def check():
    """Standardised residuals of each simulated chunk about the image the
    sampler's model expects for the catalog it was drawn from (patches of the
    stars within 16 pixels, plus the preparation's fixed light), on unmasked
    pixels; and the same for the real pixels of the window."""
    from messier_shared.common import load_params
    from messier_shared.regions_data import residuals

    params = load_params("params_r")
    sl, _ = rd.saturated_table(rd.pixel_model())

    def stats(z):
        mad = 1.4826 * (z - z.median()).abs().median().item()
        return f"mean {z.mean():+.3f}, robust sd {mad:.3f}, rms {(z**2).mean().sqrt():.3f}, |z|>3: {(z.abs() > 3).float().mean():.4f}"  # fmt: skip

    zs = {"simulated": [], "real": []}
    for reg, i, (a, b), rect in chunks():
        d = load_data(name(reg, i))
        fr = d["truths"]["law"]["locs"] + np.array([rect[0], rect[2]])
        drop = (np.abs(fr[:, None, :] - sl[None]).max(-1) < 1e-6).any(1) if len(sl) else np.zeros(len(fr), bool)  # fmt: skip
        z = residuals(d, params, drop)[d["valid"]]
        real = load_data(f"new_real_{reg}")
        fr = real["truths"]["law"]["locs"] + np.array(rd.REGIONS[reg])[[0, 2]]
        dr = (np.abs(fr[:, None, :] - sl[None]).max(-1) < 1e-6).any(1) if len(sl) else np.zeros(len(fr), bool)  # fmt: skip
        zr = residuals(real, params, dr)[a : a + SIZE, b : b + SIZE][d["valid"]]
        zs["simulated"].append(z)
        zs["real"].append(zr)
        print(f"{name(reg, i)}: simulated {stats(z)} | real {stats(zr)}")
    for k, v in zs.items():
        print(f"all chunks, {k}: {stats(torch.cat(v))}   (standard normal: sd 1, |z|>3: 0.0027)")  # fmt: skip


def launch(gpus):
    logs = os.path.join(HERE, "logs")
    names = [name(reg, i) for reg, i, _, _ in chunks()]
    for j, g in enumerate(gpus):
        mine = names[j :: len(gpus)]
        if not mine:
            continue
        cmd = [sys.executable, os.path.join(SHARED, "run_sampler.py"), *mine, "--gpu", str(g), "--config", CONFIG]  # fmt: skip
        log = open(os.path.join(logs, f"bench_gpu{g}.log"), "a")
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE, start_new_session=True)  # fmt: skip
        print(f"pid {p.pid}: GPU {g}: {' '.join(mine)}")


def window(o, off):
    """A full-region run restricted to a chunk's window, in its coordinates
    (sources outside stay, as around any image)."""
    a, b = off
    shift = torch.tensor([a, b], dtype=torch.float32)
    return dict(
        o, locs=o["locs"] - shift, true_locs=o["true_locs"] - shift,
        valid=o["valid"][a : a + SIZE, b : b + SIZE], shape=(SIZE, SIZE),
    )  # fmt: skip


def score(regions):
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    torch.set_num_threads(4)
    results = {}
    for reg in regions:
        real_run = f"new_real_{reg}_{CONFIG}_s0"
        have_real = os.path.exists(os.path.join(me.RUNS, real_run + ".pt"))
        cases = [("benchmark", "law"), ("benchmark", "perturbed")]
        cases += [("real", "law"), ("real", "capped")] if have_real else []
        for kind, truth in cases:
            gen = torch.Generator().manual_seed(0)
            blocks, sums, n = [], [], 0
            for r, i, off, _ in chunks():
                if r != reg:
                    continue
                if kind == "benchmark":
                    path = os.path.join(me.RUNS, f"{name(reg, i)}_{CONFIG}_s0.pt")
                    if not os.path.exists(path):
                        continue
                    o, d = me.load(f"{name(reg, i)}_{CONFIG}_s0")
                    o = me.with_truth(o, d, truth)
                else:
                    o, d = me.load(real_run)
                    o = window(me.with_truth(o, d, truth), off)
                blocks += ev.block_metrics(o, gen, block=me.BLOCK)
                sums.append(me.block_sums(o, gen))
                n += 1
            if not n:
                continue
            tag = f"{reg}_{kind}_{truth}"
            S = ev.summarize(blocks, gen)
            ev.manuscript_figures(S, os.path.join(FIGS, f"ms_{tag}"), size=8)
            print(f"\n=== {tag}: {n} chunks, {len(blocks)} blocks")
            ev.report(tag, S)
            c = me.criteria({k: torch.cat([s[k] for s in sums]) for k in me.KEYS})
            print("criteria:", me.line(c))
            results[tag] = dict(criteria=c, chunks=n, summary=S)
    torch.save(results, os.path.join(OUT, "benchmark.pt"))


# --------------------------------------------------------------------------
# Diagnostic: stars below the flux limit, and the prior's density
ARMS = dict(A="bench", B="benchB", C="benchC", D="benchD")
NO_FAINT, MATCHED = ("B", "D"), ("C", "D")
DIAG_BINS = ((19.0, 23.0), (19.0, 22.0), (22.0, 23.0), (23.0, 24.0))


def sparse_chunks():
    return [(i, off, rect) for reg, i, off, rect in chunks() if reg == "sparse"]


def sparse_density():
    """Catalog stars at or above the prior's flux limit per square pixel of
    the whole sparse development region ("law" conversion)."""
    d = load_data("new_real_sparse")
    t = d["truths"]["law"]
    H, W = d["image"].shape
    ins = ((t["locs"] >= 0) & (t["locs"] < np.array([H, W]))).all(1)
    return float((ins & rd.truth_keep(d, t)).sum()) / (H * W)


def diag_build():
    from messier_shared.common import load_params

    rd.world_model = rd.pixel_model
    limit = float(load_params("params_r")["flux_lower"])
    mu = sparse_density()
    print(f"flux limit {limit:.4f} nmgy; fitted density {load_params('params_r')['counts_rate']:.5f}, sparse region's {mu:.5f} per px^2")  # fmt: skip
    for i, off, rect in sparse_chunks():
        for arm in ("B", "C", "D"):
            n = f"{ARMS[arm]}_sparse_{i}"
            if os.path.exists(os.path.join(rd.OUT, f"{n}.pt")):
                raise SystemExit(f"{n} exists; not overwriting")
        a = load_data(f"bench_sparse_{i}")
        b = rd.build_new(f"benchB_sparse_{i}", rect, world="on", seed=SIM_SEED, min_flux=limit)  # fmt: skip
        for arm, src in (("C", a), ("D", b)):
            c = dict(src, name=f"{ARMS[arm]}_sparse_{i}", params_override=dict(src["params_override"], counts_rate=mu))  # fmt: skip
            rd._save(c, c["name"])
        print(f"chunk {i}: built", flush=True)


def diag_check():
    """The four arms' datasets: what differs and what must not."""
    from messier_shared.common import load_params
    from messier_shared.simulate import make_layout

    params = load_params("params_r")
    for i, off, rect in sparse_chunks():
        D = {arm: load_data(f"{ARMS[arm]}_sparse_{i}") for arm in ARMS}
        a, b = D["A"], D["B"]
        same_truth = all(
            np.array_equal(D[x]["truths"][v][k], a["truths"][v][k])
            for x in "BCD" for v in ("law", "perturbed") for k in ("locs", "flux")
        )  # fmt: skip
        same_image = torch.equal(D["C"]["image"], a["image"]) and torch.equal(D["D"]["image"], b["image"])  # fmt: skip
        same_prep = all(torch.equal(D[x]["valid"], a["valid"]) for x in "BCD") and torch.equal(D["C"]["fixed_light"], a["fixed_light"]) and torch.equal(D["D"]["fixed_light"], b["fixed_light"])  # fmt: skip
        only_density = all(
            {k: v for k, v in D[y]["params_override"].items() if k != "counts_rate"} == D[x]["params_override"]
            for x, y in (("A", "C"), ("B", "D"))
        )  # fmt: skip
        # the light taken out: image and fixed light, A minus B, on unmasked pixels
        v = a["valid"]
        diff = (a["image"] - b["image"])[v].double()
        fx = (a["fixed_light"] - b["fixed_light"])[v].double()

        # pixel-scale roughness of the difference against that of the noise:
        # shared noise cancels, leaving the smooth light of faint stars
        def rough(x, v=v):
            return (x[:, 1:] - x[:, :-1])[v[:, 1:] & v[:, :-1]].double().std().item() / 2**0.5  # fmt: skip

        t = a["truths"]["law"]
        ins = ((t["locs"] >= 0) & (t["locs"] < SIZE)).all(1)
        keep = rd.truth_keep(a, t)
        lay = {x: make_layout(dict(params, **D[x]["params_override"]), SIZE, SIZE, 16, 40, pad=8) for x in "AC"}  # fmt: skip
        q = {x: float(lay[x].global_slots().on_prob().mean()) for x in "AC"}
        print(
            f"chunk {i}: truth identical in all arms {same_truth}; images A=C, B=D {same_image}; masks equal, fixed light A=C, B=D {same_prep}; overrides differ only in density {only_density}\n"
            f"   stars inside: {int(ins.sum())}, below the limit {int((ins & ~keep).sum())} ({(ins & ~keep).sum() / ins.sum():.0%})\n"
            f"   light removed (A - B): mean {diff.mean():.2f}, median {diff.median():.2f}, max {diff.max():.1f} counts; pixel-to-pixel roughness of the difference {rough(a['image'] - b['image']):.3f} against {rough(a['image']):.2f} for the image itself\n"
            f"   fixed light A - B: mean {fx.mean():.2f} counts; fitted background A {a['params_override']['background']:.2f}, B {b['params_override']['background']:.2f}\n"
            f"   slot on-probability A {q['A']:.4f}, C {q['C']:.4f} (ratio {q['C'] / q['A']:.4f}; density ratio {D['C']['params_override']['counts_rate'] / params['counts_rate']:.4f})",
            flush=True,
        )  # fmt: skip


def diag_launch(gpus):
    logs = os.path.join(HERE, "logs")
    names = [f"{ARMS[arm]}_sparse_{i}" for i, _, _ in sparse_chunks() for arm in "BCD"]
    for j, g in enumerate(gpus):
        mine = names[j :: len(gpus)]
        if not mine:
            continue
        cmd = [sys.executable, os.path.join(SHARED, "run_sampler.py"), *mine, "--gpu", str(g), "--config", CONFIG]  # fmt: skip
        log = open(os.path.join(logs, f"diag_gpu{g}.log"), "a")
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE, start_new_session=True)  # fmt: skip
        print(f"pid {p.pid}: GPU {g}: {' '.join(mine)}")


def diag_sums(o, gen):
    """Per-block sums: the criteria's, plus counts by magnitude range and the
    count of every source (posterior mean and truth)."""
    s = me.block_sums(o, gen)
    o = ev.drop_masked(o)
    H, W = o["shape"]
    nbw = -(-W // me.BLOCK)
    nb = len(s["cells"])
    bid = lambda x: (x[:, 0] // me.BLOCK).long() * nbw + (x[:, 1] // me.BLOCK).long()  # noqa: E731
    m, tm = ev.inside(o["locs"], (H, W)), ev.inside(o["true_locs"], (H, W))
    em, tmag = ev.mags(o["fluxes"]), ev.mags(o["true_fluxes"])
    for lo, hi in DIAG_BINS + ((-99.0, 99.0),):
        e, t = m & (em >= lo) & (em < hi), tm & (tmag >= lo) & (tmag < hi)
        s[f"est {lo:g}-{hi:g}"] = torch.zeros(nb, dtype=torch.float64).index_add_(0, bid(o["locs"][e]), torch.full((int(e.sum()),), 1.0 / o["num_catalogs"], dtype=torch.float64))  # fmt: skip
        s[f"true {lo:g}-{hi:g}"] = torch.zeros(nb, dtype=torch.float64).index_add_(0, bid(o["true_locs"][t]), torch.ones(int(t.sum()), dtype=torch.float64))  # fmt: skip
    return s


def diag_score(truth="law", reps=4000):
    os.makedirs(OUT, exist_ok=True)
    torch.set_num_threads(4)
    S, secs = {}, {}
    for arm, prefix in ARMS.items():
        parts = []
        secs[arm] = []
        for i, _, _ in sparse_chunks():
            o, d = me.load(f"{prefix}_sparse_{i}_{CONFIG}_s0")
            secs[arm].append(o["seconds"])
            # the same generator seed in every arm: the same catalogs are matched
            parts.append(diag_sums(me.with_truth(o, d, truth), torch.Generator().manual_seed(100 + i)))  # fmt: skip
        S[arm] = {k: torch.cat([p[k] for p in parts]).numpy() for k in parts[0]}
    n = len(S["A"]["cells"])
    assert all(np.array_equal(S[a]["true"], S["A"]["true"]) and np.array_equal(S[a]["cells"], S["A"]["cells"]) for a in S)  # fmt: skip
    idx = np.random.default_rng(0).integers(0, n, (reps, n))  # shared: paired
    stats = {"count ratio 19-23": lambda s: s["est"] / s["true"]}
    for lo, hi in DIAG_BINS[1:]:
        stats[f"count ratio {lo:g}-{hi:g}"] = lambda s, k=f"{lo:g}-{hi:g}": s[f"est {k}"] / s[f"true {k}"]  # fmt: skip
    stats |= {
        "count bias per 8x8 region": lambda s: (s["est -99-99"] - s["true -99-99"]) / s["cells"],
        "count cov90": lambda s: s["cov_count"] / s["cells"],
        "flux cov90": lambda s: s["cov_flux"] / s["cells"],
        "precision": lambda s: s["em"] / s["et"],
        "recall": lambda s: s["tm"] / s["tt"],
    }  # fmt: skip
    val = {}  # arm -> stat -> (estimate, bootstrap draws)
    for arm in S:
        val[arm] = {}
        for k, f in stats.items():
            est = f({q: v.sum() for q, v in S[arm].items()})
            bs = np.array([f({q: v[j].sum() for q, v in S[arm].items()}) for j in idx])
            val[arm][k] = (float(est), bs)
    contrasts = {
        "B - A (no faint stars)": dict(B=1, A=-1),
        "C - A (matched density)": dict(C=1, A=-1),
        "D - A (both)": dict(D=1, A=-1),
        "effect of faint stars removed": dict(B=0.5, D=0.5, A=-0.5, C=-0.5),
        "effect of matched density": dict(C=0.5, D=0.5, A=-0.5, B=-0.5),
        "interaction": dict(D=1, A=1, B=-1, C=-1),
    }
    lines = [f"Diagnostic on the four sparse chunks ({n} blocks of 32 px), truth: {truth}; standard errors in brackets (paired over blocks for differences)", ""]  # fmt: skip
    lines.append("| measure | " + " | ".join(f"arm {a}" for a in S) + " | " + " | ".join(contrasts) + " |")  # fmt: skip
    lines.append("|" + "---|" * (len(S) + len(contrasts) + 1))
    out = {}
    for k in stats:
        cells = [f"{val[a][k][0]:.3f} ({val[a][k][1].std():.3f})" for a in S]
        out[k] = {a: (val[a][k][0], float(val[a][k][1].std())) for a in S}
        for cn, w in contrasts.items():
            e = sum(c * val[a][k][0] for a, c in w.items())
            se = float(sum(c * val[a][k][1] for a, c in w.items()).std())
            out[k][cn] = (e, se)
            cells.append(f"{e:+.3f} ({se:.3f}){'*' if abs(e) > 2 * se else ''}")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += ["", "seconds per chunk: " + "; ".join(f"arm {a} {np.mean(v):.0f}" for a, v in secs.items()), "* beyond two standard errors"]  # fmt: skip
    text = "\n".join(lines)
    print(text)
    open(os.path.join(OUT, f"diagnostic_{truth}.md"), "w").write(text + "\n")
    torch.save(out, os.path.join(OUT, f"diagnostic_{truth}.pt"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "check", "launch", "score", "diag-build", "diag-check", "diag-launch", "diag-score"])  # fmt: skip
    ap.add_argument("--truth", default="law")
    ap.add_argument("--gpus", type=int, nargs="+")
    ap.add_argument("--regions", nargs="+", default=list(OFFSETS))
    args = ap.parse_args()
    if args.what == "build":
        build()
    elif args.what == "check":
        check()
    elif args.what == "launch":
        launch(args.gpus)
    elif args.what == "diag-build":
        diag_build()
    elif args.what == "diag-check":
        diag_check()
    elif args.what == "diag-launch":
        diag_launch(args.gpus)
    elif args.what == "diag-score":
        diag_score(args.truth)
    else:
        score(args.regions)


if __name__ == "__main__":
    main()
