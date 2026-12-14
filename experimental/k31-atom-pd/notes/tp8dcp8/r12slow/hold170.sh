#!/bin/bash
# hold170.sh: from the login node, runner dB (node 170). R12 decode-graph slowdown (B=14/18 ~3x in P/D) isolation.
# Standalone TP8/DCP8 decode (realistic routing, graphs 1..24), arms run in order given by ARMS (default "A B C"):
#   A: r6-hipq + r12c-hipq (R12 as run: #2604 on)       B: r6-hipq + r12c (#2604 off)
#   C: r5-kda + r11all (no AR/AttnRes fusion, = R11 decode)
# Extra arms via ARM_<X>="tree override" env. Log: runs/r12slow_hold170.log.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
LOG=$W/runs/r12slow_hold170.log
BS=${BS:-2 6 10 14 18 22 15 16}
ARMS=${ARMS:-A B C}
say() { echo "$(date -u +%T) $*" | tee -a $LOG; }
waitlog() { until grep -q "^EXIT" $1 2>/dev/null; do sleep 15; done; }
if [ -z "$SKIP_PREP" ]; then
  waitlog $W/runner/logs/dB-prep-170.log
  grep -q PREP_ALL_OK $W/runner/logs/dB-prep-170.log || { say "prep failed: $(tail -3 $W/runner/logs/dB-prep-170.log | tr '\n' ' ')"; exit 1; }
  say "prep ok"
fi
MOUNT="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro"
R6=$W/src/atom-k31-tp8-decode-r6-hipq; R5=$W/src/atom-k31-tp8-decode-r5-kda; O=$W/overrides
ARM_A=${ARM_A:-"$R6 $O/nightly-tp8dcp8-1p2d-c64-k2bench-r12c-hipq.yaml"}
ARM_B=${ARM_B:-"$R6 $O/nightly-tp8dcp8-1p2d-c64-k2bench-r12c.yaml"}
ARM_C=${ARM_C:-"$R5 $O/nightly-tp8dcp8-1p2d-c64-k2bench-r11all.yaml"}
bench() {  # arm label tree override gsm8k_n profbs
  local out run
  out=$(RUNNER=dB IP=10.245.152.149 TREE=$3 OVR=$4 LABEL=$2 BS="$BS" PROF_BS="$6" GSM8K_N=$5 \
    NIGHTLY_EXTRA_MOUNTS="$MOUNT" NIGHTLY_AITER="decode $W/src/aiter-topk-longrow-ov" bash $W/notes/tp8dcp8/hipq/bench_server185.sh 2>&1)
  run=$(echo "$out" | awk '/^launched/{print $2}'); say "$1 ($2) -> $run"
  [ -n "$run" ] || { say "$1: launch failed: $out"; return 1; }
  t0=$(date +%s); until [ -s $run/VERDICT ]; do sleep 20; [ $(( $(date +%s) - t0 )) -lt 3600 ] || { say "$1 timeout"; return 1; }; done
  until ! ls $W/runner/queue-dB/ | grep -q "hipq-bench-$(basename $run).running"; do sleep 5; done
  say "$1: $(tail -1 $run/VERDICT) | $(grep agentx $run/bench_table.txt | tr -s ' ' | tr '\n' ';')"
}
for a in $ARMS; do
  v=ARM_$a; set -- ${!v}
  lab=${LABEL_PREFIX:-r12slow}-$(echo $a | tr A-Z a-z)
  bench $a $lab $1 $2 ${GSM8K_N:-0} "${PROF_BS-18}"
done
say "done $ARMS"
