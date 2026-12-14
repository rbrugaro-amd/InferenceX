#!/bin/bash
# bench.sh <label> <tree> <override> <gsm8k_n> [BS] [PROF_BS]: from the login node, one standalone TP8/DCP8 decode bench on
# node 189 (runner x0, notes/tp8dcp8/kda/bench_server189.sh) with the decode aiter overlay src/aiter-topk-longrow-ov and
# the amd_kernels mount; waits for its VERDICT and the node job, appends a line to runs/kda_bench.log.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
LOG=$W/runs/kda_bench.log
say() { echo "$(date -u +%T) $*" | tee -a $LOG; }
MOUNT="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro"
out=$(RUNNER=x0 IP=10.245.146.22 TREE=$2 OVR=$3 LABEL=$1 BS="${5:-8 16 24}" PROF_BS="${6-16}" GSM8K_N=$4 \
  NIGHTLY_EXTRA_MOUNTS="$MOUNT" NIGHTLY_AITER="decode $W/src/aiter-topk-longrow-ov" bash $W/notes/tp8dcp8/kda/bench_server189.sh 2>&1)
run=$(echo "$out" | awk '/^launched/{print $2}'); say "$1 -> $run"
[ -n "$run" ] || { say "$1: launch failed: $out"; exit 1; }
t0=$(date +%s); until [ -s $run/VERDICT ]; do sleep 20; [ $(( $(date +%s) - t0 )) -lt 4800 ] || { say "$1 timeout"; exit 1; }; done
until ! ls $W/runner/queue-x0/ | grep -q "kda-bench-$(basename $run).running"; do sleep 5; done
say "$1: $(tail -1 $run/VERDICT) | $(grep agentx $run/bench_table.txt | tr -s ' ' | tr '\n' ';')"
