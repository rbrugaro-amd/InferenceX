#!/bin/bash
# ab_arms.sh: plan item #9 GPU validation: solo TP8/DCP8 prefill A/B on ONE node, one arm at a time (solo_prefill.sh
# only queues; the runner would start queued scripts in parallel). Each arm is validate/d5_rowtail_comm.sh ->
# solo_prefill.sh: the profile's "solo-graphs" prefill server, R2 override, real-AL GSM8K 400, then a 136K-token
# torch-profiler trace. Both arms mount src/aiter-qr-rs-ag (the fly row-tail backend needs it).
#   base   TREE=src/atom-k31-tp8-rowtail-comm   ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8
#   local  TREE=src/atom-k31-tp8-attnres-local  same + ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES=1
# From the login node, detached:  RUNNER=<role> IP=<ip> setsid nohup bash .../ab_arms.sh [arm ...] > log 2>&1 &
# Then: python3 notes/tp8dcp8/rowtail_comm/rowtail_breakdown.py runs/*_k31-tp8-attnres-*
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
source $W/notes/tp8dcp8/validate/common.sh
for v in RUNNER IP; do [ -n "${!v}" ] || { echo "ab_arms.sh: $v is required"; exit 2; }; done
BASE_ENV="ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8"
for arm in ${*:-base local}; do
  case $arm in
    base)  tree=$W/src/atom-k31-tp8-rowtail-comm; env="$BASE_ENV" ;;
    local) tree=$W/src/atom-k31-tp8-attnres-local; env="$BASE_ENV ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES=1" ;;
    *) echo "ab_arms.sh: unknown arm $arm"; continue ;;
  esac
  while ls runner/queue-$RUNNER/ | grep -q "\.running$"; do sleep 30; done
  echo "$(date -u +%T) start $arm: $(git -C $tree rev-parse --short=12 HEAD) $env"
  TREE=$tree ROWTAIL_ENV="$env" AITER_OVERLAYS=$AITER_QR_RS_AG GSM8K_N=${GSM8K_N:-400} GSM8K_MIN=0.98 \
    PHASES="warm profile@PROF_CTX=136000" LABEL=k31-tp8-attnres-$arm \
    bash $VAL/d5_rowtail_comm.sh || { echo "arm $arm failed to queue"; continue; }
  sleep 20
  until ! ls runner/queue-$RUNNER/ | grep -q "solo-prefill-.*k31-tp8-attnres-$arm.*\.\(sh\|running\)$"; do sleep 30; done
  echo "$(date -u +%T) done $arm: $(cat $(ls -td runs/*_k31-tp8-attnres-$arm | head -1)/VERDICT 2>/dev/null | tail -2)"
  sleep 30
done
