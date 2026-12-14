#!/bin/bash
# run_ab.sh [arm ...]: from the login node (setsid nohup). The 2-node P/D finishing-step A/B of
# notes/TP8_DCP8_PD_FINISH_OVERHEAD_2026-12-10.md: 1P TP8/DCP8 on s0 (165) + 1D TP8/DCP8 on s1 (241), real AL (GSM8K gate
# per arm), then driver/pdfinish/bench.sh, then stop. Arms (default: base defer defer-sync):
#   base        src/atom-k31-tp8-step-prof (cf934a683 + profiler), overrides/nightly-tp8dcp8-1p1d-pdfinish.yaml
#   defer       src/atom-k31-tp8-pd-finish, ...-pdfinish-defer.yaml       (ATOM_PD_PRODUCER_DEFER_OUTPUT=1)
#   defer-sync  src/atom-k31-tp8-pd-finish, ...-pdfinish-defer-sync.yaml  (+ ATOM_PD_DEFER_SYNC_SCHEDULE=1)
#   offbase     src/atom-k31-tp8-pd-finish, ...-pdfinish.yaml             (port present, flags off)
#   prof        src/atom-k31-tp8-step-prof, ...-pdfinish-prof.yaml       (base + ATOM_TORCH_PROFILER_DIR, for the probe phase)
#   nosync      src/atom-k31-tp8-pd-finish, ...-pdfinish-nosync.yaml     (ATOM_REPLAYSSM_HOST_PREFILL_PARK + ATOM_KDA_HOST_CU_SEQLENS)
#   nosync-defer                          ...-pdfinish-nosync-defer.yaml (+ ATOM_PD_PRODUCER_DEFER_OUTPUT)
#   r4          src/atom-k31-tp8-prefill-r4, ...-pdfinish-r4.yaml        (nosync-defer + r3 row-tail flags = R4 prefill env)
# Writes runs/PD_OVERHEAD_LOCK for the whole A/B; a file runs/PD_OVERHEAD_STOP stops it after the current arm's stop.
# RESUME_RUN=<run_dir>: the first arm is that already-launched run (its bench already queued): wait, stop, analyze.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
P=${P:-s0:10.245.148.78}; D=${D:-s1:10.245.156.25}
LOG=$W/notes/pdfinish/run_ab.log
say() { echo "$(date -u +%FT%TZ) $*" | tee -a $LOG; }
echo "$(date -u +%FT%TZ) PD finishing-step A/B (pd-finish agent): $P $D arms ${*:-base defer defer-sync}" > $W/runs/PD_OVERHEAD_LOCK
for arm in ${@:-base defer defer-sync}; do
  [ -f $W/runs/PD_OVERHEAD_STOP ] && { say "STOP file: not starting $arm"; break; }
  case $arm in
    base) SRC=$W/src/atom-k31-tp8-step-prof; OV=$W/overrides/nightly-tp8dcp8-1p1d-pdfinish.yaml ;;
    defer) SRC=$W/src/atom-k31-tp8-pd-finish; OV=$W/overrides/nightly-tp8dcp8-1p1d-pdfinish-defer.yaml ;;
    defer-sync) SRC=$W/src/atom-k31-tp8-pd-finish; OV=$W/overrides/nightly-tp8dcp8-1p1d-pdfinish-defer-sync.yaml ;;
    offbase) SRC=$W/src/atom-k31-tp8-pd-finish; OV=$W/overrides/nightly-tp8dcp8-1p1d-pdfinish.yaml ;;
    prof) SRC=$W/src/atom-k31-tp8-step-prof; OV=$W/overrides/nightly-tp8dcp8-1p1d-pdfinish-prof.yaml ;;
    nosync) SRC=$W/src/atom-k31-tp8-pd-finish; OV=$W/overrides/nightly-tp8dcp8-1p1d-pdfinish-nosync.yaml ;;
    nosync-defer) SRC=$W/src/atom-k31-tp8-pd-finish; OV=$W/overrides/nightly-tp8dcp8-1p1d-pdfinish-nosync-defer.yaml ;;
    r4) SRC=$W/src/atom-k31-tp8-prefill-r4; OV=$W/overrides/nightly-tp8dcp8-1p1d-pdfinish-r4.yaml ;;
    *) say "unknown arm $arm"; continue ;;
  esac
  if [ -n "$RESUME_RUN" ]; then RUN=$RESUME_RUN; RESUME_RUN=; say "$arm: resuming $RUN"; else
  out=$(PREFILL="$P" DECODE="$D" OVERRIDE=$OV SKIP_GATE=1 PERF_CLIENT=0 PERF_SYNTHETIC_AL=off RUN_LABEL=k31-pdfinish-$arm \
    PREFILL_ATOM_SRC=$SRC DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r2b ROWTAIL_AITER=1 TP8_GEMM=1 bash driver/launch_tp8dcp8.sh 2>&1)
  RUN=$(echo "$out" | sed -n 's/^perf run //p')
  [ -d "$RUN" ] || { say "$arm: launch failed: $out"; break; }
  say "$arm: $RUN ($(git -C $SRC log --oneline -1 | cut -c1-60))"
  # BENCH_ENV: extra environment for bench.sh / pdfinish_load.py (PHASES, *_CONC, PYSPY, PROFILE_EP, ...).
  echo "$BENCH_ENV bash $W/driver/pdfinish/bench.sh $RUN" | runner/q ${P%%:*} bench-$(basename $RUN) >/dev/null; fi
  t0=$(date +%s)
  until grep -qE "bench done|no bench|timeout waiting" $RUN/arm.log 2>/dev/null; do
    [ $(( $(date +%s) - t0 )) -gt 9000 ] && { say "$arm: bench did not finish in 2.5 h"; break; }
    sleep 60; done
  say "$arm: $(grep -E 'gsm8k|bench' $RUN/arm.log | tr '\n' ' ' | cut -c1-600)"
  bash driver/stop.sh $RUN >/dev/null 2>&1
  for r in ${P%%:*} ${D%%:*}; do
    until [ -z "$(ls runner/queue-$r | grep -E '^stop-.*\.(sh|running)$')" ]; do sleep 15; done; done
  # The GPUs release their memory some seconds after the containers go; prep_node.sh refuses until then.
  sleep ${STOP_SETTLE_S:-120}
  say "$arm: stopped"
  python3 -I $W/driver/pdfinish/analyze.py $RUN >> $LOG 2>&1
done
rm -f $W/runs/PD_OVERHEAD_LOCK
say "A/B done"
