"""The partition of the M2 frame (experiments/m2/field.py): run in its own
process, because a process works on one cluster (the other tests use M71)."""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHECK = """
import sys
sys.path.insert(0, sys.argv[1])
from messier_shared import cluster, regions as rg, regions_data as rd
f = cluster.field()
r0, r1, c0, c1 = rg.TEST
assert (r1 - r0) % 16 == 0 and (c1 - c0) % 16 == 0
e0, e1, d0, d1 = f.EARLIER_REGION
assert r0 <= e0 and e1 <= r1 and c0 <= d0 and d1 <= c1
out, forb = rg.outside(), rg.forbidden()
assert not (out & forb).any()
assert forb[r0 - rg.GAP : r1 + rg.GAP, c0 - rg.GAP : c1 + rg.GAP].all()
assert not forb[r0 - rg.GAP - 1, c0] and not forb[r0, c1 + rg.GAP]
rg.check_allowed(out)
fp = rg.footprint()
assert fp[r0:r1, c0:c1].all()
for name, rect in rd.REGIONS.items():
    rd.check_rect(rect)
    a0, a1, b0, b1 = rect
    assert (a1 - a0) % 16 == 0 and (b1 - b0) % 16 == 0 and fp[a0:a1, b0:b1].all()
try:
    rd.check_rect(rg.TEST)
    raise SystemExit("the target was not refused")
except ValueError:
    pass
print("ok")
"""


def test_m2_partition_excludes_target_and_gap():
    env = dict(os.environ, SMCDET_CLUSTER=os.path.join(HERE, "..", "experiments", "m2"))
    out = subprocess.run(
        [sys.executable, "-c", CHECK, os.path.join(HERE, "..", "experiments")],
        env=env,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-2000:]
