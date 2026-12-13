"""GPU-aware job scheduler for the head-to-head experiments.

The server is shared. A job is started on a GPU only if, at that moment,
    - none of our jobs is running on it,
    - no other process uses more than OTHER_MEM_MB of its memory, and
    - its utilization is below MAX_UTIL percent.
At most `max_gpus` of our jobs run at once (default 6, leaving headroom for
others). GPU state is re-queried before every start; if no GPU qualifies, the
scheduler waits. The state seen at each start is written to the job's log.
"""

import os
import subprocess
import time

OTHER_MEM_MB = 500
MAX_UTIL = 10


def _query(args):
    out = subprocess.run(
        ["nvidia-smi", f"--query-{args}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [[v.strip() for v in line.split(",")] for line in out.strip().splitlines()]


def gpu_state():
    """{index: dict(util, mem_used, procs=[(pid, mem)])}."""
    gpus = {}
    uuid_to_idx = {}
    for idx, uuid, util, mem in _query("gpu=index,uuid,utilization.gpu,memory.used"):
        uuid_to_idx[uuid] = int(idx)
        gpus[int(idx)] = dict(util=int(util), mem_used=int(mem), procs=[])
    for row in _query("compute-apps=gpu_uuid,pid,used_memory"):
        if len(row) < 3 or row[0] not in uuid_to_idx:
            continue
        gpus[uuid_to_idx[row[0]]]["procs"].append((int(row[1]), int(row[2])))
    return gpus


RUN_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run.py")


def is_experiment_job(pid):
    """True if pid is a run.py job of this experiment, possibly started by
    another scheduler (so two schedulers never put jobs on one GPU)."""
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            args = f.read().split(b"\0")
    except OSError:
        return False
    return any(a.decode(errors="replace") == RUN_SCRIPT for a in args)


def free_gpus(state, our_pids, allowed):
    """GPUs on which a new job may start (our_pids: {gpu: pid})."""
    out = []
    for g in allowed:
        s = state.get(g)
        if s is None or g in our_pids:
            continue
        if any(is_experiment_job(pid) for pid, _ in s["procs"]):
            continue
        others = sum(m for pid, m in s["procs"] if pid not in our_pids.values())
        if others > OTHER_MEM_MB or s["util"] >= MAX_UTIL:
            continue
        out.append(g)
    return out


def run_jobs(jobs, log_dir, cwd, allowed=range(8), max_gpus=6, poll=15):
    """Run jobs = [(name, argv without --gpu)], appending ["--gpu", g].

    Returns the list of failed job names.
    """
    os.makedirs(log_dir, exist_ok=True)
    pending = list(jobs)
    running = {}  # gpu -> (name, Popen, file)
    failures = []
    start = time.time()
    print(f"{len(pending)} jobs; up to {max_gpus} GPUs", flush=True)
    while pending or running:
        for g, (name, proc, f) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                f.close()
                del running[g]
                if rc != 0:
                    failures.append(name)
                print(f"[gpu {g}] {name}: rc={rc}", flush=True)
        if pending and len(running) < max_gpus:
            state = gpu_state()
            our = {g: p.pid for g, (_, p, _) in running.items()}
            for g in free_gpus(state, our, allowed):
                if not pending or len(running) >= max_gpus:
                    break
                name, argv = pending.pop(0)
                f = open(os.path.join(log_dir, f"{name}.log"), "w")
                f.write(
                    f"# start {time.strftime('%H:%M:%S')} gpu {g} state {state[g]}\n"
                )
                f.flush()
                proc = subprocess.Popen(
                    argv + ["--gpu", str(g)],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    cwd=cwd,
                )
                running[g] = (name, proc, f)
        time.sleep(poll)
    print(f"done in {(time.time() - start) / 60:.1f} min; {len(failures)} failures")
    for name in failures:
        print("FAILED:", name)
    return failures
