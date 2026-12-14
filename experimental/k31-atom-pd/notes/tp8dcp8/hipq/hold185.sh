#!/bin/bash
# hold185.sh: from the login node, on runner dA (node 185, assigned): after the node prep, the #2604 port's CPU unit job,
# then two standalone R12 benches in a row on tree src/atom-k31-tp8-decode-r6-hipq (r5-kda + the port):
#   off: overrides/nightly-tp8dcp8-1p2d-c64-k2bench-r12c.yaml       (R12 decode flags)
#   on:  overrides/nightly-tp8dcp8-1p2d-c64-k2bench-r12c-hipq.yaml  (+ ATOM_HIGH_PRIORITY_COMPUTE_STREAM=1), GSM8K 400
# each at B = $BS (graphs for 1..24 captured 24 -> 1) with a 2 s profile at B=11. Log: runs/hipq_hold185.log.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
LOG=$W/runs/hipq_hold185.log
TREE=$W/src/atom-k31-tp8-decode-r6-hipq
BS=${BS:-11 15 16}
say() { echo "$(date -u +%T) $*" | tee -a $LOG; }
waitlog() { until grep -q "^EXIT" $1 2>/dev/null; do sleep 15; done; }
waitlog $W/runner/logs/dA-prep-hipq-185.log
grep -q PREP_ALL_OK $W/runner/logs/dA-prep-hipq-185.log || { say "prep failed: $(tail -3 $W/runner/logs/dA-prep-hipq-185.log | tr '\n' ' ')"; exit 1; }
say "prep ok"
echo "bash $W/notes/tp8dcp8/hipq/unit_job.sh r6 $TREE" | $W/runner/q dA hipq-unit-r6
MOUNT="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro"
bench() {  # label override gsm8k_n
  local out run
  out=$(RUNNER=dA IP=10.245.145.133 TREE=$TREE OVR=$2 LABEL=$1 BS="$BS" PROF_BS=11 GSM8K_N=$3 \
    NIGHTLY_EXTRA_MOUNTS="$MOUNT" NIGHTLY_AITER="decode $W/src/aiter-topk-longrow-ov" bash $W/notes/tp8dcp8/hipq/bench_server185.sh 2>&1)
  run=$(echo "$out" | awk '/^launched/{print $2}'); say "$1 -> $run"
  [ -n "$run" ] || { say "$1: launch failed: $out"; return 1; }
  t0=$(date +%s); until [ -s $run/VERDICT ]; do sleep 20; [ $(( $(date +%s) - t0 )) -lt 2400 ] || { say "$1 timeout"; return 1; }; done
  until ! ls $W/runner/queue-dA/ | grep -q "hipq-bench-$(basename $run).running"; do sleep 5; done
  say "$1: $(tail -1 $run/VERDICT) | $(grep agentx $run/bench_table.txt | tr -s ' ' | tr '\n' ';')"
}
waitlog $W/runner/logs/dA-hipq-unit-r6.log; say "unit: $(grep -a 'passed\|failed\|error' $W/runner/logs/dA-hipq-unit-r6.log | tail -3 | tr '\n' ' ')"
bench hipq-r12-off $W/overrides/nightly-tp8dcp8-1p2d-c64-k2bench-r12c.yaml 0
bench hipq-r12-on $W/overrides/nightly-tp8dcp8-1p2d-c64-k2bench-r12c-hipq.yaml 400
say "done"
