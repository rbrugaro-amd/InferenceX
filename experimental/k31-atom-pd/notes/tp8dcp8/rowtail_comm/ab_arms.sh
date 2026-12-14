#!/bin/bash
# ab_arms.sh: plan item #3 GPU validation, step 2 (after bench_node.sh): the server A/B on ONE node. Queues one solo
# prefill per arm on runner $RUNNER (notes/tp8dcp8/validate/d5_rowtail_comm.sh -> solo_prefill.sh: the profile's
# "solo-graphs" TP8/DCP8 prefill server, R2 override, real-AL GSM8K, then a 136K-token torch-profiler trace), all arms on
# the same ATOM tree and the same aiter overlay (src/aiter-qr-rs-ag also changes the stock all-reduce, so the NCCL
# baseline arm mounts it too). Only the row-tail env differs. From the login node:
#   RUNNER=<role> IP=<ip> bash notes/tp8dcp8/rowtail_comm/ab_arms.sh [arm ...]
# Arms (default: nccl ca flyfp flyfp_ovl nccl_ovl flyint8_ovl; ~25 min each without GSM8K, ~45 min with 400):
#   nccl         ATOM_K3_ROW_TAIL_COMM=nccl (baseline)                         GSM8K 0
#   nccl_ovl     nccl + ATOM_K3_ROW_TAIL_SHARED_OVERLAP=1 (overlap alone)      GSM8K 100
#   ca           custom-AR IPC RS/AG (bf16, exact)                             GSM8K 100
#   flyfp        FlyDSL Lamport RS/AG level FP (exact)                         GSM8K 100
#   flyfp_ovl    flyfp + shared overlap                                        GSM8K 100
#   flyint8_ovl  FlyDSL RS INT8 (gathers exact) + shared overlap               GSM8K 400, >= 0.98
#   flyint4_ovl  FlyDSL RS INT4 + shared overlap                               GSM8K 400, >= 0.98
#   qr_ovl       QuickReduce INT4 RS (#8968) + ca gathers + overlap; needs QR_SO=<module_quick_reduce_scatter.so that
#                bench_node.sh rebuilt with #8968> (mounted through a one-file overlay made here)    GSM8K 400
# Then: python3 notes/tp8dcp8/rowtail_comm/rowtail_breakdown.py runs/*_k31-tp8-rowtail-*   (median 8K-step span / comm
# ms per arm, vs the nccl arm). Server log check: grep "Kimi-K3 row tail" runs/<arm>/solo0/server.log shows the path of
# every (op, shape) once; "row tail comm (fly): ca=True qr=False fly=fp" is the build line.
# Pass (plan D5): row-tail comm <= 75 ms per 8K step (from ~139) and GSM8K >= 0.98 on the arm that is kept; the exact
# arms must also match nccl GSM8K within noise.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
for v in RUNNER IP; do [ -n "${!v}" ] || { echo "ab_arms.sh: $v is required"; exit 2; }; done
TREE=${TREE:-$W/src/atom-k31-tp8-rowtail-comm}
OVL=${OVL:-$AITER_QR_RS_AG}
[ -d $TREE ] || { echo "ab_arms.sh: no tree $TREE"; exit 2; }
ARMS=${*:-"nccl ca flyfp flyfp_ovl nccl_ovl flyint8_ovl"}
OV="ATOM_K3_ROW_TAIL_SHARED_OVERLAP=1"
for arm in $ARMS; do
  overlays=$OVL; n=100; min=0.98
  case $arm in
    nccl)        env="ATOM_K3_ROW_TAIL_COMM=nccl"; n=0 ;;
    nccl_ovl)    env="ATOM_K3_ROW_TAIL_COMM=nccl $OV" ;;
    ca)          env="ATOM_K3_ROW_TAIL_COMM=ca" ;;
    flyfp)       env="ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=fp" ;;
    flyfp_ovl)   env="ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=fp $OV" ;;
    flyint8_ovl) env="ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8 $OV"; n=400 ;;
    flyint4_ovl) env="ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int4 $OV"; n=400 ;;
    qr_ovl)
      [ -f "$QR_SO" ] || { echo "ab_arms.sh: qr_ovl needs QR_SO=<rebuilt module_quick_reduce_scatter.so>"; exit 2; }
      so_dir=$W/runs/rowtail-qr-so-$(md5sum < $QR_SO | cut -c1-8); mkdir -p $so_dir
      cp -n $QR_SO $so_dir/module_quick_reduce_scatter.so
      echo "new  /app/aiter-test/aiter/jit/module_quick_reduce_scatter.so" > $so_dir/BASE_MD5
      echo "AITER_EXTRA_MOUNTS=\"-v $so_dir/module_quick_reduce_scatter.so:/app/aiter-test/aiter/jit/module_quick_reduce_scatter.so:ro\"" > $so_dir/mounts.env
      echo "$QR_SO" > $so_dir/SOURCE_COMMIT
      overlays="$OVL $so_dir"
      env="ATOM_K3_ROW_TAIL_COMM=qr $OV"; n=400 ;;
    *) echo "ab_arms.sh: unknown arm $arm"; exit 2 ;;
  esac
  echo "arm $arm: $env (GSM8K $n)"
  TREE=$TREE ROWTAIL_ENV="$env" AITER_OVERLAYS="$overlays" GSM8K_N=$n GSM8K_MIN=$min \
    PHASES="warm profile@PROF_CTX=136000" LABEL=k31-tp8-rowtail-$arm \
    bash $VAL/d5_rowtail_comm.sh
done
