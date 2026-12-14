#!/bin/bash
# ab.sh: prefill r3 solo A/B on ONE node (after unit_tests.sh passed), one arm at a time, ~10 min per arm. From the login
# node, detached, only when the runner is idle:
#   RUNNER=s0 IP=10.245.148.78 setsid nohup bash notes/tp8dcp8/prefill_r3/ab.sh [arm ...] > runs/prefill_r3_ab.log 2>&1 &
# Arms (default: base r3):
#   base     src/atom-k31-tp8-rowtail-comm, ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8         GSM8K 0
#   r3       src/atom-k31-tp8-prefill-r3, same + FLY_AG_CA + LOCAL_FRONT + LOCAL_ATTN_RES (the R3 override's row tail)  GSM8K 400
#   r3_prof  r3 + ATOM_STEP_PROFILE=1 (the override has it; checks its cost)                                    GSM8K 0
# Then: python3 notes/tp8dcp8/router_local/cats.py runs/*_k31-tp8-prefill-r3-<arm> ...   (keep outputs on NFS)
set -eo pipefail
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
for v in RUNNER IP; do [ -n "${!v}" ] || { echo "ab.sh: $v is required"; exit 2; }; done
FLY="ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8"
R3="$FLY ATOM_K3_ROW_TAIL_FLY_AG_CA=1 ATOM_K3_ROW_TAIL_LOCAL_FRONT=1 ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES=1"
for arm in ${*:-base r3}; do
  case $arm in
    base)    tree=$W/src/atom-k31-tp8-rowtail-comm; env="$FLY"; n=0 ;;
    r3)      tree=$W/src/atom-k31-tp8-prefill-r3; env="$R3"; n=400 ;;
    r3_prof) tree=$W/src/atom-k31-tp8-prefill-r3; env="$R3 ATOM_STEP_PROFILE=1"; n=0 ;;
    *) echo "ab.sh: unknown arm $arm"; exit 2 ;;
  esac
  while ls runner/queue-$RUNNER/ | grep -q "\.\(running\|sh\)$"; do sleep 30; done
  echo "$(date -u +%T) start $arm: $env ($tree, GSM8K $n)"
  TREE=$tree ROWTAIL_ENV="$env" GSM8K_N=$n GSM8K_MIN=0.98 PHASES="warm profile@PROF_CTX=136000" \
    LABEL=k31-tp8-prefill-r3-$arm bash notes/tp8dcp8/validate/d5_rowtail_comm.sh
  sleep 20
  while ls runner/queue-$RUNNER/ | grep -q "solo-prefill-.*k31-tp8-prefill-r3-$arm\.\(sh\|running\)$"; do sleep 30; done
  echo "$(date -u +%T) done $arm: $(tail -1 $(ls -td runs/*_k31-tp8-prefill-r3-$arm | head -1)/VERDICT 2>/dev/null)"
  sleep 30
done
