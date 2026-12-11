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
    dev_benchmark.py launch --gpus G [G ...]  misspec_run.py on the chunks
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
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402
import misspec_eval as me  # noqa: E402
import regions_data as rd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = "S40_t16_i4_l8"
SIZE, SIM_SEED = 64, 1
# offsets (row, col) of the chunks within each region: multiples of 32, so
# tiles and checkerboard colors coincide with the full-region run's
OFFSETS = dict(
    dense=[(64 * i, 32) for i in range(5)], sparse=[(0, 64 * j) for j in range(4)]
)
OUT = os.path.join(HERE, "results", "misspec", "benchmark")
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
    from common import load_params
    from misspec_realism import residuals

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
        cmd = [sys.executable, os.path.join(HERE, "misspec_run.py"), *mine, "--gpu", str(g), "--config", CONFIG]  # fmt: skip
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "check", "launch", "score"])
    ap.add_argument("--gpus", type=int, nargs="+")
    ap.add_argument("--regions", nargs="+", default=list(OFFSETS))
    args = ap.parse_args()
    if args.what == "build":
        build()
    elif args.what == "check":
        check()
    elif args.what == "launch":
        launch(args.gpus)
    else:
        score(args.regions)


if __name__ == "__main__":
    main()
