#!/bin/bash
# Waits until all eight GPUs have been idle for 10 minutes, then runs the
# fewer-particles comparison (PARTICLES_PLAN.md): M71 first, then M2, the 32
# refit_syn images of each spread over the GPUs, both settings.
cd "$(dirname "$0")"; P=$PWD/../.venv/bin/python; idle=0
while [ $idle -lt 10 ]; do
  if [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" -eq 0 ]; then idle=$((idle+1)); else idle=0; fi
  sleep 60
done
echo "$(date) GPUs idle; launching"
for g in 0 1 2 3 4 5 6 7; do
  names=$(for k in $(seq $g 8 31); do echo -n "refit_syn_$k "; done)
  ( for job in m71:S40H:k25m100 m71:S40H:k50m50 m2:S128H:k25m100 m2:S128H:k50m50; do IFS=: read c s t <<< "$job"
      (cd $c && $P ../messier_shared/run_sampler.py $names --config ${s}_t16_i4_l8_${t}_pois --gpu $g >> logs/particles_${t}_gpu$g.log 2>&1)
    done ) &
done
wait; echo "$(date) all runs finished"
