#!/bin/bash
# runner.sh <role>: long-lived process on one allocation; runs scripts dropped into queue-<role>/ (one at a time per file).
R=$1; B=/shared_nfs/rbrugaro/infx_k31_atom/runner; Q=$B/queue-$R; L=$B/logs; mkdir -p $Q $L
echo "runner $R up on $(hostname) job ${SLURM_JOB_ID:-?} $(date -u +%FT%TZ)" > $L/runner-$R.status
while true; do
  touch $B/heartbeat-$R
  for f in $Q/*.sh; do
    [ -e "$f" ] || continue
    n=$(basename "$f" .sh); mv "$f" "$Q/$n.running"
    ( bash "$Q/$n.running" > "$L/$R-$n.log" 2>&1; echo "EXIT $?" >> "$L/$R-$n.log"; mv "$Q/$n.running" "$Q/$n.done" ) &
  done
  sleep 2
done
