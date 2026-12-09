#!/bin/bash
# stall_watch.sh <RUN> [MODE=gate|scored]: tail-based prefill stall detector over every prefill log of a run, one check per 30 s.
# Stall signals (per prefill): "Timeout occurred for rank", "Abandoned .* offload save", or the last 12 engine stat lines all
# Running>0 at 0.0 prompt tok/s. Writes $R/STALL_<role> (first hit; evidence dir path) and an orchestrator log line. In
# MODE=scored it only records (never restarts anything): the run is then marked suspect in $R/RUN_SUSPECT.
RUN=$1; MODE=${2:-scored}; N=/shared_nfs/rbrugaro/k3pd; R=$N/runs/$RUN; source $R/TOPOLOGY
say() { echo "$(date -u +%T) stall_watch[$MODE]: $*" | tee -a $N/final_orchestrator.log; }
while true; do
  for e in $PREFILLS; do role=${e%%:*}; [ -f $R/STALL_$role ] && continue; L=$(ls -t $R/$role/prefill-*.log 2>/dev/null | head -1); [ -n "$L" ] || continue
    s=$(grep -a -m1 -o "Timeout occurred for rank[^.]*" $L); [ -z "$s" ] && s=$(grep -a -m1 -o "Abandoned .* offload save" $L)
    if [ -z "$s" ]; then z=$(grep -a "Engine 000:" $L | tail -12 | awk '/Avg prompt throughput: 0.0 tokens/ && /Running: [1-9]/' | wc -l); [ "$z" = 12 ] && s="Running>0 at 0 prompt tok/s for 12 stat lines"; fi
    if [ -n "$s" ]; then echo "$(date -u +%T) $s" > $R/STALL_$role; say "$role: $s"; [ "$MODE" = scored ] && echo "$role $(date -u +%T) $s" >> $R/RUN_SUSPECT; fi
  done; sleep 30; done
