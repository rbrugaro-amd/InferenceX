#!/bin/bash
# hold2.sh: from the login node, holding runs/node190.lock: unit job, then three standalone benches on 190 in a row
# (same-node baseline r3-fmoe, A-only r4-dsa, final all-flags r4-dsa with GSM8K), each waiting for the last's VERDICT;
# drops the lock at the end. Log: runs/dsa_hold2.log.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W; source $W/notes/tp8dcp8/dsa/lock190.sh
LOG=$W/runs/dsa_hold2.log
say() { echo "$(date -u +%T) $*" | tee -a $LOG; }
waitlog() { until grep -q "^EXIT" $1 2>/dev/null; do sleep 15; done; }
echo "bash $W/notes/tp8dcp8/dsa/unit_job.sh r4final $W/src/atom-k31-tp8-decode-r4-dsa" | $W/runner/q s1 dsa-unit-r4final
waitlog $W/runner/logs/s1-dsa-unit-r4final.log; say "unit: $(grep -a 'passed\|failed\|combine_check' $W/runner/logs/s1-dsa-unit-r4final.log | tail -3 | tr '\n' ' ')"
MOUNT="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro"
bench() {  # label tree override gsm8k_n
  local out run
  out=$(DROP=0 RUNNER=s1 IP=10.245.154.214 TREE=$2 OVR=$3 LABEL=$1 BS="8 16 24" PROF_BS=16 GSM8K_N=$4 \
    NIGHTLY_EXTRA_MOUNTS="$MOUNT" NIGHTLY_AITER="decode $W/src/aiter-topk-longrow-ov" bash $W/notes/tp8dcp8/dsa/bench_server190.sh 2>&1)
  run=$(echo "$out" | awk '/^launched/{print $2}'); say "$1 -> $run"
  [ -n "$run" ] || { say "$1: launch failed: $out"; return 1; }
  t0=$(date +%s); until [ -s $run/VERDICT ]; do sleep 20; [ $(( $(date +%s) - t0 )) -lt 2400 ] || { say "$1 timeout"; return 1; }; done
  until ! ls $W/runner/queue-s1/ | grep -q "dsa-bench-$(basename $run).running"; do sleep 5; done
  say "$1: $(cat $run/VERDICT | tail -1) | $(grep agentx $run/bench_table.txt | tr -s ' ' | tr '\n' ';')"
}
bench dsa-srv-base190 $W/src/atom-k31-tp8-decode-r3-fmoe $W/overrides/nightly-tp8dcp8-1p2d-c64-k2bench-r10check.yaml 0
bench dsa-srv-r11a $W/src/atom-k31-tp8-decode-r4-dsa $W/overrides/nightly-tp8dcp8-1p2d-c64-k2bench-r11a.yaml 0
bench dsa-srv-r11final $W/src/atom-k31-tp8-decode-r4-dsa $W/overrides/nightly-tp8dcp8-1p2d-c64-k2bench-r11all.yaml 400
echo 'docker ps --format "{{.Names}}" | grep -v crusoe || echo "no containers"' | $W/runner/q s1 dsa-psck3
waitlog $W/runner/logs/s1-dsa-psck3.log; say "containers: $(grep -v EXIT $W/runner/logs/s1-dsa-psck3.log | tr '\n' ' ')"
grep -q "no containers" $W/runner/logs/s1-dsa-psck3.log && drop_lock190 && say "lock dropped"
