#!/usr/bin/env python
"""Number-of-histories test for the grouped checkerboard.

Runs Cw2 and Cw4 with (K, M) = (num_groups, particles_per_group) in
CONFIGS on a subset of real regions, writing results/ktest_K<K>_M<M>/<method>/.
The (100, 100) baseline is the main study's results/<method>/.

Usage: ktest.py [--gpus 0 1 ...] [--dry-run]
"""

import argparse
import os
import queue
import subprocess
import sys
import threading
import time

from common import HERE, load_config

CONFIGS = [(1000, 10), (1000, 100), (10000, 10), (100, 1000)]
METHODS = ["Cw4", "Cw2"]
REGIONS = [0, 3, 5, 8]
SEEDS = [0, 1, 2]


def tag(K, M):
    return f"ktest_K{K}_M{M}"


def jobs():
    out = []
    # largest first
    for K, M in sorted(CONFIGS, key=lambda c: -c[0] * c[1]):
        for m in METHODS:
            for i in REGIONS:
                for s in SEEDS:
                    out.append((K, M, m, f"real:{i}", s))
    return out


def result_path(cfg, K, M, method, image, seed):
    return os.path.join(
        cfg.paths.results, tag(K, M), method, f"{image.replace(':', '')}_seed{seed}.pt"
    )


def worker(gpu, q, log_dir, failures):
    while True:
        try:
            K, M, method, image, seed = q.get_nowait()
        except queue.Empty:
            return
        name = f"{tag(K, M)}_{method}_{image.replace(':', '')}_{seed}"
        with open(os.path.join(log_dir, f"{name}.log"), "w") as f:
            rc = subprocess.call(
                [sys.executable, os.path.join(HERE, "run.py"), method, image, str(seed)]
                + ["--gpu", str(gpu), "--tag", tag(K, M), "--set"]
                + [
                    f"checkerboard.num_groups={K}",
                    f"checkerboard.particles_per_group={M}",
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
                cwd=HERE,
            )
        if rc != 0:
            failures.append(name)
        print(f"[gpu {gpu}] {name}: rc={rc}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", type=int, nargs="*", default=list(range(8)))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    todo = [j for j in jobs() if not os.path.exists(result_path(cfg, *j))]
    print(f"{len(todo)} jobs on GPUs {args.gpus}", flush=True)
    if args.dry_run:
        for j in todo:
            print(j)
        return
    log_dir = os.path.join(HERE, "logs", "ktest")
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
