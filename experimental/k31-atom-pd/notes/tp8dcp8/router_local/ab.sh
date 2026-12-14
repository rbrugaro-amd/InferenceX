#!/bin/bash
# ab.sh: plan item #8 server A/B on ONE node (solo TP8/DCP8 prefill, R2 override, 136K-context torch-profiler trace,
# real-AL GSM8K), one arm at a time (prep_node refuses foreign containers). From the login node, detached:
#   RUNNER=s0 IP=10.245.148.78 setsid nohup bash notes/tp8dcp8/router_local/ab.sh [arm ...] > runs/router_local_ab.log 2>&1 &
# Arms (default: base new new_agca):
#   base     src/atom-k31-tp8-rowtail-comm, ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8      GSM8K 0
#   new      src/atom-k31-tp8-router-local, same + ATOM_K3_ROW_TAIL_LOCAL_FRONT=1                        GSM8K 400
#   new_agca new + ATOM_K3_ROW_TAIL_FLY_AG_CA=1 (exact gathers on ca's IPC gather)                       GSM8K 400
#   new_ovl  new + ATOM_K3_ROW_TAIL_SHARED_OVERLAP=1                                                     GSM8K 100
#   agca     base env + ATOM_K3_ROW_TAIL_FLY_AG_CA=1 on the router-local tree (LOCAL_FRONT off)            GSM8K 0
# Both trees with the aiter overlay src/aiter-qr-rs-ag (fly needs it). Then:
#   python3 notes/tp8dcp8/rowtail_comm/rowtail_breakdown.py runs/*_k31-tp8-routerlocal-*
set -eo pipefail
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
for v in RUNNER IP; do [ -n "${!v}" ] || { echo "ab.sh: $v is required"; exit 2; }; done
FLY="ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8"
for arm in ${*:-base new new_agca}; do
  case $arm in
    base)    tree=$W/src/atom-k31-tp8-rowtail-comm; env="$FLY"; n=0 ;;
    new)     tree=$W/src/atom-k31-tp8-router-local; env="$FLY ATOM_K3_ROW_TAIL_LOCAL_FRONT=1"; n=400 ;;
    new_agca) tree=$W/src/atom-k31-tp8-router-local; env="$FLY ATOM_K3_ROW_TAIL_LOCAL_FRONT=1 ATOM_K3_ROW_TAIL_FLY_AG_CA=1"; n=400 ;;
    agca)    tree=$W/src/atom-k31-tp8-router-local; env="$FLY ATOM_K3_ROW_TAIL_FLY_AG_CA=1"; n=0 ;;
    new_ovl) tree=$W/src/atom-k31-tp8-router-local; env="$FLY ATOM_K3_ROW_TAIL_LOCAL_FRONT=1 ATOM_K3_ROW_TAIL_SHARED_OVERLAP=1"; n=100 ;;
    *) echo "ab.sh: unknown arm $arm"; exit 2 ;;
  esac
  while ls runner/queue-$RUNNER/ | grep -q "\.running$"; do sleep 30; done
  echo "$(date -u +%T) start $arm: $env ($tree, GSM8K $n)"
  TREE=$tree ROWTAIL_ENV="$env" GSM8K_N=$n GSM8K_MIN=0.98 PHASES="warm profile@PROF_CTX=136000" \
    LABEL=k31-tp8-routerlocal-$arm bash notes/tp8dcp8/validate/d5_rowtail_comm.sh
  sleep 20
  while ls runner/queue-$RUNNER/ | grep -q "solo-prefill-.*k31-tp8-routerlocal-$arm\.\(sh\|running\)$"; do sleep 30; done
  echo "$(date -u +%T) done $arm: $(tail -1 $(ls -td runs/*_k31-tp8-routerlocal-$arm | head -1)/VERDICT 2>/dev/null)"
  sleep 30
done
