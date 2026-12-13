#!/usr/bin/env python
"""Run all jobs of the head-to-head experiment, one worker per GPU.

Jobs whose result file already exists are skipped, so this can be rerun.

Usage: launch.py [--gpus 0 1 2 ...] [--dry-run]
"""

import argparse
import os
import queue
import subprocess
import sys
import threading
import time

from common import HERE, load_config


def jobs(cfg):
    real = [f"real:{i}" for i in range(cfg.regions.num_real)]
    synth = [f"synth:{i}" for i in range(cfg.synthetic.num_images)]
    seeds = list(cfg.seeds)
    out = []
    # longest jobs first
    out += [("D", im, s) for im in real for s in seeds]
    out += [("R20", im, s) for im in real for s in seeds[:2]]
    out += [("R", im, s) for im in real for s in seeds]
    out += [(m, im, s) for m in ("Cw4", "Cw2r6", "Cw2") for im in real for s in seeds]
    out += [("Cw0", im, s) for im in real for s in seeds]
    out += [("D0", im, s) for im in real for s in seeds]
    out += [(m, im, seeds[0]) for m in ("D", "R") for im in synth]
    out += [(m, im, seeds[0]) for m in ("Cw4", "Cw2", "Cw0") for im in synth]
    return out


def result_path(cfg, method, image, seed):
    return os.path.join(
        cfg.paths.results, method, f"{image.replace(':', '')}_seed{seed}.pt"
    )


def worker(gpu, q, log_dir, failures):
    while True:
        try:
            method, image, seed = q.get_nowait()
        except queue.Empty:
            return
        log = os.path.join(log_dir, f"{method}_{image.replace(':', '')}_{seed}.log")
        with open(log, "w") as f:
            rc = subprocess.call(
                [sys.executable, os.path.join(HERE, "run.py"), method, image, str(seed)]
                + ["--gpu", str(gpu)],
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=HERE,
            )
        if rc != 0:
            failures.append((method, image, seed, log))
        print(f"[gpu {gpu}] {method} {image} seed {seed}: rc={rc}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, nargs="*", default=list(range(8)))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    todo = [j for j in jobs(cfg) if not os.path.exists(result_path(cfg, *j))]
    print(f"{len(todo)} jobs to run on GPUs {args.gpus}", flush=True)
    if args.dry_run:
        for j in todo:
            print(j)
        return

    log_dir = os.path.join(HERE, "logs", "jobs")
    os.makedirs(log_dir, exist_ok=True)
    q = queue.Queue()
    for j in todo:
        q.put(j)
    failures = []
    start = time.time()
    threads = [
        threading.Thread(target=worker, args=(g, q, log_dir, failures))
        for g in args.gpus
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"done in {(time.time() - start) / 60:.1f} min; {len(failures)} failures")
    for f in failures:
        print("FAILED:", f)


if __name__ == "__main__":
    main()
