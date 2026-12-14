#!/bin/bash
# launch_fullstack.sh: from the login node, detached. PREFILL="role:ip" DECODE="roleA:ipA roleB:ipB" [GEMM_DIR] [MOE_DIR].
# Phase A: real-AL accuracy gate (GSM8K 400 through P/D, no client). Phase B (only if A passes): fresh restart, synthetic
# AL, AgentX C=64 for the full hour. Both with the full prefill stack (overrides/endpoints-1p8-fullstack-1d16-dspark-c64.yaml).
# SKIP_GATE=1 skips phase A (perf only, synthetic AL). RUN_LABEL names the perf run (default k31-fullstack-c64-1h).
# PREFILL_OVERLAY (default src/overlay-k31-prefill-dspark-full2; relative to the workspace or absolute) picks the prefill overlay.
set -o pipefail
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
GEMM_DIR=${GEMM_DIR:-$W/src/gemm-k31-prefill/v3_1}; MOE_DIR=${MOE_DIR:-$W/src/moe-k31-prefill/offsite_sp801}
common() { export STAGGER_S=30 CONFIG_KEY=kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg SRT_RECIPE=override_2p1d_dp16_c48 \
  IMAGE_PROFILE=endpoints-dspark LOCAL_OVERRIDE=${OVERRIDE:-$W/overrides/endpoints-1p8-fullstack-1d16-dspark-c64.yaml} PREWARM=1 \
  PREFILL_OVERLAY=$(realpath ${PREFILL_OVERLAY:-$W/src/overlay-k31-prefill-dspark-full2}) PREFILL_GEMM=$GEMM_DIR PREFILL_MOE=$MOE_DIR DECODE_AITER=${DECODE_AITER:-$W/src/aiter-megamoe-decode-v3} PREFILL_GEMM_BF16=${PREFILL_GEMM_BF16:-$W/src/gemm-k31-prefill/bf16} DECODE_GEMM=${DECODE_GEMM:-$W/src/gemm-k31-decode} DECODE_OVERLAY=${DECODE_OVERLAY:-$W/src/overlay-k31-decode-dspark-d1} DECODE_EXTRA_AITER=${DECODE_EXTRA_AITER:-$W/src/aiter-d1-strided} GSM8K_MIN=0.95 PREFILL_GATE=1; }
if [ "${SKIP_GATE:-0}" != 1 ]; then
common; export SYNTHETIC_AL=off GSM8K_N=400 CLIENT=0
RA=$(bash driver/launch.sh k31-fullstack-gate 2>&1 | grep launched | awk '{print $2}'); echo "gate run $RA"
until grep -qE "CLIENT=0: servers left up|FATAL" $RA/arm.log 2>/dev/null; do sleep 30; done
grep "gsm8k" $RA/arm.log; bash driver/stop.sh $RA
grep -q "FATAL" $RA/arm.log && { echo "gate failed, not launching the perf run"; exit 2; }
sleep 60; fi
common; export SYNTHETIC_AL=golden GSM8K_N=400 CLIENT=1
RB=$(bash driver/launch.sh ${RUN_LABEL:-k31-fullstack-c64-1h} 2>&1 | grep launched | awk '{print $2}'); echo "perf run $RB"
FIRST=${DECODE%% *}; echo "bash $W/driver/snapshot_loop.sh $RB ${SNAP_S:-600}" | runner/q ${FIRST%%:*} snapshot-$(basename $RB)
