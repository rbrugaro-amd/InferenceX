#!/bin/bash
# launch_tp8dcp8.sh: from the login node, detached. vLLM-layout comparison run (1P TP8/DCP8 + 2D TP8/DCP8, nightly1204
# image + src/atom-k31-ring-pd), kept apart from launch_fullstack.sh (PP8xTP1 + ADP16/EP16, endpoints images).
# PREFILL="role:ip" DECODE="roleA:ipA roleB:ipB" [OVERRIDE] [SKIP_GATE=1] [RUN_LABEL] [R2=1] [ROWTAIL_AITER=1|<dir>]
# [PERF_CLIENT=0] [PERF_SYNTHETIC_AL=off].
# [MONO=1]: decode nodes run src/atom-k31-ring-pd-mono (DECODE_ATOM_SRC) with OVERRIDE defaulting to the -mono override
# (ATOM_K3_MONO_DCP_PD_DECODE=1); unset keeps the current tree and override. notes/TP8_DCP8_MONO_DECODE_2026-12-10.md.
# Phase A (unless SKIP_GATE=1): real-AL GSM8K gate, CLIENT=0. Phase B: fresh restart, synthetic AL, AgentX for the hour.
set -o pipefail
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
# [R2=1]: notes/TP8_DCP8_KERNEL_WORK_PLAN_2026-12-10.md section 3. Prefill runs src/atom-k31-tp8-prefill-r2
# (PREFILL_ATOM_SRC), decodes src/atom-k31-tp8-decode-r2 (DECODE_ATOM_SRC), OVERRIDE defaults to
# overrides/nightly-tp8dcp8-1p2d-c64-r2.yaml and TP8_GEMM to 1. Explicit PREFILL_ATOM_SRC / DECODE_ATOM_SRC / OVERRIDE /
# TP8_GEMM win. Unset keeps the current trees and override. Set before MONO so the r2 decode tree wins over -mono.
if [ "${R2:-0}" = 1 ]; then
  export PREFILL_ATOM_SRC=${PREFILL_ATOM_SRC:-$W/src/atom-k31-tp8-prefill-r2}
  export DECODE_ATOM_SRC=${DECODE_ATOM_SRC:-$W/src/atom-k31-tp8-decode-r2}
  OVERRIDE=${OVERRIDE:-$W/overrides/nightly-tp8dcp8-1p2d-c64-r2.yaml}
  TP8_GEMM=${TP8_GEMM:-1}
fi
# PREFILL_ATOM_SRC alone (without R2) also passes through to driver/launch.sh (prefill nodes only, nightly1204).
[ -z "$PREFILL_ATOM_SRC" ] || export PREFILL_ATOM_SRC
# [ROWTAIL_AITER=1]: mount the aiter QR reduce-scatter + Lamport RS/AG overlay (src/aiter-qr-rs-ag: aiter#8968 + #9522
# over image aiter b1bf2baa8) on the prefill; ROWTAIL_AITER=<dir> mounts another overlay dir (e.g. src/aiter-qr-rs,
# #8968 alone). It changes the prefill's stock all-reduce (#9522), so only with the ATOM wiring (plan item #3) and after
# D1. Unset = no aiter overlay, as before. NIGHTLY_AITER (driver/launch.sh, serve.sh) passes through if set explicitly.
case "${ROWTAIL_AITER:-0}" in
  0) ;;
  1) export NIGHTLY_AITER=${NIGHTLY_AITER:-"prefill $W/src/aiter-qr-rs-ag"} ;;
  *) export NIGHTLY_AITER=${NIGHTLY_AITER:-"prefill $ROWTAIL_AITER"} ;;
esac
if [ "${MONO:-0}" = 1 ]; then
  export DECODE_ATOM_SRC=${DECODE_ATOM_SRC:-$W/src/atom-k31-ring-pd-mono}
  OVERRIDE=${OVERRIDE:-$W/overrides/nightly-tp8dcp8-1p2d-gtttier-c64-mono.yaml}
fi
common() { export STAGGER_S=30 CONFIG_KEY=kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg SRT_RECIPE=override_1p3d_tp8_c48 \
  IMAGE_PROFILE=nightly1204 LOCAL_OVERRIDE=${OVERRIDE:-$W/overrides/nightly-tp8dcp8-1p2d-gtttier-c64.yaml} PREWARM=1 \
  GSM8K_MIN=0.95 PREFILL_GATE=1; }
# [TP8_GEMM=1]: mount the TP8/DCP8 tuned aiter GEMM rows (src/gemm-k31-tp8dcp8-{prefill,decode}; nightly1204 image only;
# notes/TP8_DCP8_PREFILL_PROFILE_AND_TUNING_2026-12-10.md). Unset = no tables, as before. NIGHTLY_GEMM / NIGHTLY_EXTRA_MOUNTS
# / NIGHTLY_DECODE_MOUNTS (driver/launch.sh, serve.sh) pass through if set explicitly.
if [ "${TP8_GEMM:-0}" = 1 ]; then
  export NIGHTLY_GEMM=${NIGHTLY_GEMM:-"prefill $W/src/gemm-k31-tp8dcp8-prefill,decode $W/src/gemm-k31-tp8dcp8-decode"}
fi
if [ "${SKIP_GATE:-0}" != 1 ]; then
common; export SYNTHETIC_AL=off GSM8K_N=400 CLIENT=0
RA=$(bash driver/launch.sh ${RUN_LABEL:-k31-tp8dcp8-c64}-gate 2>&1 | grep launched | awk '{print $2}'); echo "gate run $RA"
until grep -qE "CLIENT=0: servers left up|FATAL" $RA/arm.log 2>/dev/null; do sleep 30; done
grep "gsm8k" $RA/arm.log; bash driver/stop.sh $RA
grep -q "FATAL" $RA/arm.log && { echo "gate failed, not launching the perf run"; exit 2; }
sleep 60; fi
# [PERF_CLIENT=0]: phase B stops after its gates with the servers and the router up (arm.sh CLIENT=0) and queues no
# snapshot loop, for a caller-driven load (e.g. driver/pdfinish/bench.sh). Unset = 1: the AgentX client hour, as before.
# [PERF_SYNTHETIC_AL=off]: phase B serves real acceptance, so arm.sh runs its GSM8K gate (a correctness gate for the
# caller-driven load). Unset = golden, as before.
common; export SYNTHETIC_AL=${PERF_SYNTHETIC_AL:-golden} GSM8K_N=400 CLIENT=${PERF_CLIENT:-1}
RB=$(bash driver/launch.sh ${RUN_LABEL:-k31-tp8dcp8-c64}-1h 2>&1 | grep launched | awk '{print $2}'); echo "perf run $RB"
FIRST=${DECODE%% *}
[ "$CLIENT" = 1 ] && echo "bash $W/driver/snapshot_loop.sh $RB ${SNAP_S:-600}" | runner/q ${FIRST%%:*} snapshot-$(basename $RB)
true
