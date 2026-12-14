#!/bin/bash
# holdarm.sh <runner> <ip> <label> <tree> <override> <gsm8k_n> "<BS>" "<PROF_BS>": one standalone bench arm
# (notes/tp8dcp8/hipq/bench_server185.sh), logs to runs/r12slow_hold170.log.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
LOG=$W/runs/r12slow_hold170.log
say() { echo "$(date -u +%T) $*" | tee -a $LOG; }
R=$1 IP=$2 LAB=$3 TREE=$4 OVR=$5 G=$6 BSV=$7 PB=$8
MOUNT="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro"
out=$(RUNNER=$R IP=$IP TREE=$TREE OVR=$OVR LABEL=$LAB BS="$BSV" PROF_BS="$PB" GSM8K_N=$G \
  NIGHTLY_EXTRA_MOUNTS="$MOUNT" NIGHTLY_AITER="decode $W/src/aiter-topk-longrow-ov" bash $W/notes/tp8dcp8/hipq/bench_server185.sh 2>&1)
run=$(echo "$out" | awk '/^launched/{print $2}'); say "$LAB on $R -> $run"
[ -n "$run" ] || { say "$LAB: launch failed: $out"; exit 1; }
t0=$(date +%s); until [ -s $run/VERDICT ]; do sleep 20; [ $(( $(date +%s) - t0 )) -lt 5400 ] || { say "$LAB timeout"; exit 1; }; done
until ! ls $W/runner/queue-$R/ | grep -q "hipq-bench-$(basename $run).running"; do sleep 5; done
say "$LAB: $(tail -1 $run/VERDICT) | $(grep agentx $run/bench_table.txt | awk '{printf "%s:%s ", $2, $3}')"
