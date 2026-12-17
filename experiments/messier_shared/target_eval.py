#!/usr/bin/env python
"""The single confirmation run on the frozen target (regions.TEST).

    target_eval.py test-build    rebuild the dense development dataset through
                                 the same code path under a temporary name and
                                 compare it with the one on disk (must be equal)
    target_eval.py build         prepare the target (data/datasets/
                                 new_real_target.pt) if it is not there, then
                                 write study.TARGET_DATA: the same pixels and
                                 masks with the density and background of
                                 study.PARAMS, the fixed light computed above
                                 that background; refuses to overwrite
    target_eval.py check         checks of the inputs (no sampler output)
    target_eval.py launch --gpu G  run the chosen configuration, one seed

The model, prior and sampler settings are those of the development regions
(final_eval.py); nothing is fitted here. Scoring: real_eval.py and
predictive.py, as for the development regions.
"""

import argparse
import hashlib
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from messier_shared import cluster  # noqa: E402
from messier_shared import regions as rg  # noqa: E402
from messier_shared import regions_data as rd  # noqa: E402
from messier_shared import sdss  # noqa: E402
from messier_shared.common import load_params  # noqa: E402

HERE = cluster.root()  # the cluster's folder (run from it, or set SMCDET_CLUSTER)
SHARED = os.path.dirname(os.path.abspath(__file__))
PREPARED = cluster.named("TARGET_PREPARED")  # with the field-wide prior and background
PRIOR = cluster.named("PRIOR_PARAMS")
from messier_shared.study import OFFICIAL as CONFIG  # noqa: E402
from messier_shared.study import PARAMS  # noqa: E402
from messier_shared.study import TARGET_DATA as NAME  # noqa: E402

DEV = tuple(cluster.named("DEV_PREFIX") + w for w in ("dense", "sparse"))
# the prior the target's must equal (the cluster's TARGET_PRIOR; default M71's)
PLAN = getattr(
    cluster.field(),
    "TARGET_PRIOR",
    dict(counts_rate=0.0342, flux_lower=0.2512, noise_c=0.0241),
)


def prior_name(name):
    """The prior of a dataset: a development window's own (data/params_r_<window>.pkl,
    for a cluster whose prior depends on the region) when there is one."""
    own = f"{PRIOR}_{name[len(cluster.named('DEV_PREFIX')) :]}"
    return own if os.path.exists(cluster.data(f"{own}.pkl")) else PRIOR


def path(name):
    return os.path.join(rd.OUT, f"{name}.pt")


def load(name):
    return torch.load(path(name), map_location="cpu", weights_only=False)


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def same(a, b, where=""):
    """Names of the entries of two nested dataset dicts that differ."""
    bad = []
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b):
            return [where + " (keys)"]
        for k in a:
            bad += same(a[k], b[k], f"{where}/{k}")
    elif isinstance(a, torch.Tensor):
        if not (isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)):  # fmt: skip
            bad.append(where)
    elif isinstance(a, np.ndarray):
        if not (isinstance(b, np.ndarray) and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)):  # fmt: skip
            bad.append(where)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return [where + " (length)"]
        for i, (x, y) in enumerate(zip(a, b)):
            bad += same(x, y, f"{where}[{i}]")
    elif a != b:
        bad.append(where)
    return bad


def test_build():
    tmp = "tmp_check_dense"
    assert not os.path.exists(path(tmp))
    try:
        new = rd.build_new(tmp, rg.DEV_DENSE, params_name=prior_name(DEV[0]))
        old = load(DEV[0])
        new["name"] = old["name"]
        bad = same(old, new)
    finally:
        if os.path.exists(path(tmp)):
            os.remove(path(tmp))
    print("dense development dataset rebuilt:", "identical to the one on disk" if not bad else f"DIFFERS in {bad}")  # fmt: skip
    if bad:
        raise SystemExit(1)


def build():
    if os.path.exists(path(NAME)):
        raise SystemExit(f"{path(NAME)} exists; not overwriting")
    before = {n: md5(path(n)) for n in DEV}
    if not os.path.exists(path(PREPARED)):
        rd.build_new(PREPARED, rg.TEST, allow_target=True)
    src = load(PREPARED)
    level = float(load_params(PARAMS)["background"])
    # prepared again, so that the star light the fixed light is computed from
    # is what stands above the sampler's background
    d = rd.build_new(NAME, rg.TEST, allow_target=True, params_name=PARAMS, background=level)  # fmt: skip
    changed = same(src, load(NAME))
    print("differs from the prepared target in", changed)
    moved = {"/params_override/background", "/fixed_light", "/prep/wing"}
    assert {"/name", "/params"} <= set(changed) <= {"/name", "/params"} | moved
    assert (level == src["params_override"]["background"]) == (not set(changed) & moved)
    assert before == {n: md5(path(n)) for n in DEV}
    print(f"built {NAME}: rect {d['rect']}, image {tuple(d['image'].shape)}; development datasets unchanged")  # fmt: skip


def describe(d):
    img, valid, fixed = d["image"].double(), d["valid"], d["fixed_light"].double()
    lim = d["flux_lower_r"]
    H, W = img.shape
    out = dict(shape=(H, W), masked=1 - valid.double().mean().item(), level=d["params_override"]["background"],
               fixed_median=fixed.median().item(), fixed_max=fixed.max().item(),
               fixed_wing_median=float(np.median(d["prep"]["wing"])), fixed_sat_max=float(d["prep"]["sat"].max()))  # fmt: skip
    for v in ("law", "capped"):
        t = d["truths"][v]
        ins = (t["locs"][:, 0] >= 0) & (t["locs"][:, 0] < H) & (t["locs"][:, 1] >= 0) & (t["locs"][:, 1] < W)  # fmt: skip
        out[f"truth_{v}_density"] = float((ins & (t["flux"] >= lim)).sum() / (H * W))
    return out


def check():
    d = load(NAME)
    dev = {n: load(n) for n in DEV}
    ok = True

    def report(label, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'ok' if cond else 'FAIL'}] {label}{': ' + detail if detail else ''}")

    r0, r1, c0, c1 = d["rect"]
    report(
        "rectangle is the target", tuple(d["rect"]) == tuple(rg.TEST), str(d["rect"])
    )
    shape = (rg.TEST[1] - rg.TEST[0], rg.TEST[3] - rg.TEST[2])
    report(f"shape {shape[0]} x {shape[1]}, a whole number of 16-pixel tiles", tuple(d["image"].shape) == shape and shape[0] % 16 == 0 and shape[1] % 16 == 0)  # fmt: skip
    keys = (
        "world",
        "model",
        "psf_radius",
        "flux_to_r",
        "flux_lower_r",
        "sat_rule",
    )
    for n, e in dev.items():
        report(f"settings equal to {n}", all(d[k] == e[k] for k in keys) and set(d) == set(e) and set(d["params_override"]) == set(e["params_override"]) <= {"background", "psf_row_offset"}, ", ".join(f"{k}={d[k]}" for k in keys))  # fmt: skip
        report(f"prior file of {n} as designed", e["params"] == prior_name(n), e["params"])  # fmt: skip
    report("prior file of the target", d["params"] == PARAMS, d["params"])
    p, p0 = load_params(d["params"]), load_params(PRIOR)
    moved = same(p0, p)
    report(f"only the density and background differ from {PRIOR}", set(moved) <= {"/counts_rate", "/background"}, ", ".join(moved))  # fmt: skip
    report("the dataset's background is the parameter file's", d["params_override"]["background"] == float(p["background"]), f"{p['background']:.3f}")  # fmt: skip
    report("prior as in the plan", all(abs(p[k] - v) < 1e-4 for k, v in PLAN.items()), f"density {p['counts_rate']:.5f}, flux limit {p['flux_lower']:.4f}, noise term {p['noise_c']:.4f}")  # fmt: skip
    report("image and fixed light finite", bool(torch.isfinite(d["image"]).all() and torch.isfinite(d["fixed_light"]).all()))  # fmt: skip
    report("masks and fixed light have the image's shape", d["valid"].shape == d["image"].shape == d["fixed_light"].shape and d["valid"].dtype == torch.bool)  # fmt: skip
    # the image is the frame's pixels
    F = sdss.load_frame()
    crop = torch.from_numpy(F["counts"][r0:r1, c0:c1].astype(np.float32))
    report(
        "image equals the frame's counts on the target", torch.equal(crop, d["image"])
    )
    R, C = F["counts"].shape
    pr = rd.padded(d["rect"])
    off = dict(top=max(0, -pr[0]), bottom=max(0, pr[1] - R), left=max(0, -pr[2]), right=max(0, pr[3] - C))  # fmt: skip
    report("surroundings on the frame except beyond its right edge", off["top"] == off["bottom"] == off["left"] == 0, f"border columns beyond the frame: {off['right']} (filled from the catalog)")  # fmt: skip
    a = describe(d)
    b = {n: describe(e) for n, e in dev.items()}
    print(f"{'':22s}{'target':>12s}" + "".join(f"{n:>18s}" for n in b))
    for k in a:
        if k == "shape":
            continue
        print(f"{k:22s}{a[k]:12.4f}" + "".join(f"{b[n][k]:18.4f}" for n in b))
    lo = {k: min(b[n][k] for n in b) for k in a if k != "shape"}
    hi = {k: max(b[n][k] for n in b) for k in a if k != "shape"}
    report("prepared background level within 2% of the development regions'", lo["level"] * 0.98 <= load(PREPARED)["params_override"]["background"] <= hi["level"] * 1.02)  # fmt: skip
    report("masked fraction no more than twice the development regions' largest", a["masked"] <= 2 * hi["masked"], f"{a['masked']:.4f}")  # fmt: skip
    report("catalog density of the target between the two development regions' (the design)", lo["truth_law_density"] <= a["truth_law_density"] <= hi["truth_law_density"], f"{a['truth_law_density']:.4f}")  # fmt: skip
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    if not ok:
        raise SystemExit(1)


def launch(gpu):
    logs = os.path.join(HERE, "logs")
    os.makedirs(logs, exist_ok=True)
    cmd = [sys.executable, os.path.join(SHARED, "run_sampler.py"), NAME, "--gpu", str(gpu), "--config", CONFIG]  # fmt: skip
    log = open(os.path.join(logs, f"final_{NAME}.log"), "a")
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE, start_new_session=True)  # fmt: skip
    print(f"pid {p.pid}: GPU {gpu}: {NAME} {CONFIG}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["test-build", "build", "check", "launch"])
    ap.add_argument("--gpu", type=int)
    args = ap.parse_args()
    if args.what == "test-build":
        test_build()
    elif args.what == "build":
        build()
    elif args.what == "check":
        check()
    else:
        launch(args.gpu)


if __name__ == "__main__":
    main()
