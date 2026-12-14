#!/bin/bash
# ab.sh: prefill r5 solo A/B on ONE node (after unit_tests.sh passed), one arm at a time, ~10-15 min per arm. From the login
# node, detached, only when the runner is idle:
#   RUNNER=s0 IP=10.245.148.78 setsid nohup bash notes/tp8dcp8/prefill_r5/ab.sh [arm ...] > runs/prefill_r5_ab.log 2>&1 &
# Every arm: the R4 prefill env (the reprofile's, notes/TP8_DCP8_REPROFILE_2026-12-10.md section 0) + override r4, overlay
# src/aiter-qr-rs-ag, PHASES "warm profile@PROF_CTX=136000" (8K steps at 136K context). Arms (default: base check fp8 wire fw all):
#   base   src/atom-k31-tp8-prefill-r4, R4 env                                                          GSM8K 0 (r4: 0.990)
#   check  r5 tree, R4 + MOE_INPUT_FP8 + ROUTED_WIRE + AG_GROUPED + WIRE_CHECK (plain path too, compared) GSM8K 0, warm + 32K
#   fp8    r5 tree, R4 + ATOM_K3_ROW_TAIL_MOE_INPUT_FP8=1                                              GSM8K 0
#   wire   r5 tree, R4 + ATOM_K3_ROW_TAIL_ROUTED_WIRE=1                                                GSM8K 0
#   fw     r5 tree, R4 + both                                                                          GSM8K 0
#   all    r5 tree, R4 + both + ATOM_K3_ROW_TAIL_AG_GROUPED=1                                          GSM8K 400
# Then: python3 notes/tp8dcp8/router_local/cats.py runs/*_k31-tp8-prefill-r5-<arm> ...
set -eo pipefail
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
for v in RUNNER IP; do [ -n "${!v}" ] || { echo "ab.sh: $v is required"; exit 2; }; done
R5TREE=${R5TREE:-$W/src/atom-k31-tp8-prefill-r5}
R4="ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8 ATOM_K3_ROW_TAIL_FLY_AG_CA=1 ATOM_K3_ROW_TAIL_LOCAL_FRONT=1
 ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES=1 ATOM_STEP_PROFILE=1 ATOM_PD_PRODUCER_DEFER_OUTPUT=1 ATOM_REPLAYSSM_HOST_PREFILL_PARK=1
 ATOM_KDA_HOST_CU_SEQLENS=1"
FW="ATOM_K3_ROW_TAIL_MOE_INPUT_FP8=1 ATOM_K3_ROW_TAIL_ROUTED_WIRE=1"
for arm in ${*:-base check fp8 wire fw all}; do
  phases="warm profile@PROF_CTX=136000"
  case $arm in
    base)  tree=$W/src/atom-k31-tp8-prefill-r4; env="$R4"; n=0 ;;
    check) tree=$R5TREE; env="$R4 $FW ATOM_K3_ROW_TAIL_AG_GROUPED=1 ATOM_K3_ROW_TAIL_WIRE_CHECK=1"; n=0
           phases="warm profile@PROF_CTX=32000" ;;
    fp8)   tree=$R5TREE; env="$R4 ATOM_K3_ROW_TAIL_MOE_INPUT_FP8=1"; n=0 ;;
    wire)  tree=$R5TREE; env="$R4 ATOM_K3_ROW_TAIL_ROUTED_WIRE=1"; n=0 ;;
    fw)    tree=$R5TREE; env="$R4 $FW"; n=0 ;;
    all)   tree=$R5TREE; env="$R4 $FW ATOM_K3_ROW_TAIL_AG_GROUPED=1"; n=400 ;;
    *) echo "ab.sh: unknown arm $arm"; exit 2 ;;
  esac
  env=$(echo $env)
  while ls runner/queue-$RUNNER/ | grep -q "\.\(running\|sh\)$"; do sleep 30; done
  [ -e runs/R5_AB_STOP ] && { echo "$(date -u +%T) runs/R5_AB_STOP present: stopping before $arm"; exit 3; }
  echo "$(date -u +%T) start $arm: $env ($tree, GSM8K $n)"
  TREE=$tree OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r4.yaml ROWTAIL_ENV="$env" GSM8K_N=$n GSM8K_MIN=0.98 \
    PHASES="$phases" LABEL=k31-tp8-prefill-r5-$arm bash notes/tp8dcp8/validate/d5_rowtail_comm.sh
  sleep 20
  while ls runner/queue-$RUNNER/ | grep -q "solo-prefill-.*k31-tp8-prefill-r5-$arm\.\(sh\|running\)$"; do sleep 30; done
  echo "$(date -u +%T) done $arm: $(tail -1 $(ls -td runs/*_k31-tp8-prefill-r5-$arm | head -1)/VERDICT 2>/dev/null)"
  sleep 120
done
