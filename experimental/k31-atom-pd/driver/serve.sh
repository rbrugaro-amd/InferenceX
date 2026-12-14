#!/bin/bash
# serve.sh <run_dir> <node_name>: start one plan node's ATOM server container on this host and return once it is up.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
source $INFX_REPO/benchmarks/check_env.sh
RUN_DIR=$1; NODE=$2
check_env_vars RUN_DIR NODE

PLAN=$RUN_DIR/plan.json
ROLE=$(python3 -c "import json,sys;n=[n for n in json.load(open('$PLAN'))['nodes'] if n['name']=='$NODE'][0];print(n['role'])")
IP=$(python3 -c "import json;n=[n for n in json.load(open('$PLAN'))['nodes'] if n['name']=='$NODE'][0];print(n['ip'])")
MYIP=$(ip -4 -br addr show $NIC | awk '{print $3}' | cut -d/ -f1)
[ "$MYIP" = "$IP" ] || { echo "serve.sh: $NODE belongs on $IP, this host is $MYIP"; exit 2; }

mkdir -p $RUN_DIR/$NODE $NODE_SCRATCH/flydsl_cache
ENVF=$RUN_DIR/$NODE/container.env
python3 - "$PLAN" "$NODE" > $ENVF <<'EOF'
import json, sys
node = [n for n in json.load(open(sys.argv[1]))["nodes"] if n["name"] == sys.argv[2]][0]
for k, v in node["env"].items():
    print(f"{k}={v}")
EOF
cat >> $ENVF <<ENV
ATOM_HOST_IP=$IP
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
GLOO_SOCKET_IFNAME=$NIC
NCCL_SOCKET_IFNAME=$NIC
ENV
mapfile -t ARGV < <(python3 -c "import json;n=[n for n in json.load(open('$PLAN'))['nodes'] if n['name']=='$NODE'][0];print('\n'.join(n['argv']))")

COMMON="--network host --ipc host --cap-add SYS_NICE --cap-add SYS_PTRACE --cap-add IPC_LOCK --cap-add NET_RAW
  --security-opt seccomp=unconfined --device /dev/kfd --device /dev/dri --device /dev/infiniband --group-add video
  --ulimit memlock=-1 --ulimit nofile=1048576:1048576 --shm-size 256g
  -v /shared_nfs:/shared_nfs -v $RUN_DIR/$NODE:/logs -v $NODE_SCRATCH:/scratch $IONIC_FIX"
PROFILE=$(python3 -c "import json;print(json.load(open('$PLAN'))['image_profile'])")

PRE=":"
if [ "$PROFILE" = nightly1204 ]; then
  # DECODE_ATOM_SRC (optional file): an ATOM tree whose atom/ replaces ATOM_SRC_NIGHTLY's on decode nodes only, e.g.
  # src/atom-k31-ring-pd-mono (K3 mono decode behind the Mooncake consumer under DCP). Prefill keeps ATOM_SRC_NIGHTLY.
  # PREFILL_ATOM_SRC (optional file): the same for prefill nodes only, e.g. src/atom-k31-tp8-prefill-r2.
  SRC=$ATOM_SRC_NIGHTLY
  [ "$ROLE" = decode ] && [ -f $RUN_DIR/DECODE_ATOM_SRC ] && SRC=$(cat $RUN_DIR/DECODE_ATOM_SRC)
  [ "$ROLE" = prefill ] && [ -f $RUN_DIR/PREFILL_ATOM_SRC ] && SRC=$(cat $RUN_DIR/PREFILL_ATOM_SRC)
  IMG=$IMG_NIGHTLY; MOUNTS="-v $SRC/atom:/app/ATOM/atom:ro $MC5584_MOUNTS"
  PRE="python3 -c 'import atom, mooncake.engine; from mooncake.allocator import HipGemAllocator; print(atom.__file__, mooncake.engine.__file__, HipGemAllocator)'"
elif [ "$PROFILE" != endpoints ] && [ "$PROFILE" != endpoints-dspark ]; then
  echo "serve.sh: unknown image profile $PROFILE"; exit 2
elif [ "$ROLE" = prefill ]; then
  IMG=$IMG_PREFILL; MOUNTS="$HCA_OVERLAY $K31_PREFILL_MOUNTS"
  if [ "$PROFILE" = endpoints-dspark ]; then source $W/src/overlay-k31-prefill-dspark/mounts.env; MOUNTS="$HCA_OVERLAY $OVERLAY_MOUNTS"; fi
  if [ -f $RUN_DIR/PREFILL_OVERLAY ]; then source $(cat $RUN_DIR/PREFILL_OVERLAY)/mounts.env; MOUNTS="$HCA_OVERLAY $OVERLAY_MOUNTS"; fi
  # PREFILL_GEMM (optional file): a GEMM-table dir whose mounts.env defines PREFILL_GEMM_MOUNTS (G9 tuned prefill rows).
  if [ -f $RUN_DIR/PREFILL_GEMM ]; then source $(cat $RUN_DIR/PREFILL_GEMM)/mounts.env; MOUNTS="$MOUNTS $PREFILL_GEMM_MOUNTS"; fi
  # PREFILL_MOE (optional file): a MoE-table dir whose mounts.env defines PREFILL_MOE_MOUNTS (tuned fmoe rows + kernel overlay).
  if [ -f $RUN_DIR/PREFILL_MOE ]; then source $(cat $RUN_DIR/PREFILL_MOE)/mounts.env; MOUNTS="$MOUNTS $PREFILL_MOE_MOUNTS"; fi
  # PREFILL_GEMM_BF16 (optional file): dir whose mounts.env defines PREFILL_BF16_GEMM_MOUNTS (tuned prefill bf16 rows).
  if [ -f $RUN_DIR/PREFILL_GEMM_BF16 ]; then source $(cat $RUN_DIR/PREFILL_GEMM_BF16)/mounts.env; MOUNTS="$MOUNTS $PREFILL_BF16_GEMM_MOUNTS"; fi
else
  IMG=$IMG_DECODE
  source $W/src/decode-overlay/mounts.env
  if [ "$PROFILE" = endpoints-dspark ]; then source $W/src/overlay-k31-decode-dspark/mounts.env; DP16_MOUNTS=$OVERLAY_MOUNTS; fi
  # DECODE_AITER (optional file): an aiter overlay dir whose mounts.env defines AITER_MEGAMOE_DECODE_MOUNTS; it replaces
  # AITER_FIX_MOUNTS (e.g. src/aiter-megamoe-decode: stage1 race fix + skip-empty-experts).
  if [ -f $RUN_DIR/DECODE_AITER ]; then source $(cat $RUN_DIR/DECODE_AITER)/mounts.env; AITER_FIX_MOUNTS=$AITER_MEGAMOE_DECODE_MOUNTS; fi
  # DECODE_OVERLAY (optional file): an ATOM decode overlay dir (make_overlay.sh) that replaces the profile's one,
  # e.g. src/overlay-k31-decode-dspark-d1. DECODE_EXTRA_AITER (optional file): extra aiter overlay dirs, one per
  # line, each mounts.env defining AITER_EXTRA_MOUNTS (e.g. src/aiter-d1-strided); files must not overlap DECODE_AITER.
  if [ -f $RUN_DIR/DECODE_OVERLAY ]; then source $(cat $RUN_DIR/DECODE_OVERLAY)/mounts.env; DP16_MOUNTS=$OVERLAY_MOUNTS; fi
  EXTRA_AITER=""
  if [ -f $RUN_DIR/DECODE_EXTRA_AITER ]; then for d in $(cat $RUN_DIR/DECODE_EXTRA_AITER); do source $d/mounts.env; EXTRA_AITER="$EXTRA_AITER $AITER_EXTRA_MOUNTS"; done; fi
  MOUNTS="$HCA_OVERLAY $DP16_MOUNTS $AITER_FIX_MOUNTS $EXTRA_AITER $GEMM_MOUNTS $OPUS_MOUNT -v $NODE_SCRATCH/flydsl_cache:/app/aiter-test/aiter/jit/flydsl_cache"
  # DECODE_GEMM (optional file): dir whose mounts.env defines DECODE_GEMM_K31_MOUNTS (K3.1-only decode rows on top of GEMM_MOUNTS).
  if [ -f $RUN_DIR/DECODE_GEMM ]; then source $(cat $RUN_DIR/DECODE_GEMM)/mounts.env; MOUNTS="$MOUNTS $DECODE_GEMM_K31_MOUNTS"; fi
  cat >> $ENVF <<ENV
MORI_SOCKET_IFNAME=$NIC
MORI_JIT_CACHE_DIR=/scratch/mori-jit-proxy0
RINGSHIM_MODE=lib
ENV
  # MegaMoEInternode's NIC rings and per-QP atomic buffer must live in pinned host memory for GPU-direct RDMA on these VFs.
  printf '%s\n' "${ARGV[@]}" | grep -qx mega && PRE="gcc -O2 -shared -fPIC -o /scratch/ringshim3.so $W/src/tools/ringshim3.c -ldl -lpthread && export LD_PRELOAD=/scratch/ringshim3.so"
fi
# nightly1204 only, both optional run-dir files (absent = unchanged behaviour):
# NIGHTLY_GEMM: lines "<prefill|decode|all> <dir>"; each dir's mounts.env defines NIGHTLY_GEMM_MOUNTS (tuned aiter GEMM rows
#   for this image, e.g. src/gemm-k31-tp8dcp8-prefill / -decode), mounted on the nodes of that role.
# NIGHTLY_EXTRA_MOUNTS: extra docker arguments (e.g. "-v src:dst:ro"), one per line, added on every node.
if [ "$PROFILE" = nightly1204 ]; then
  if [ -f $RUN_DIR/NIGHTLY_GEMM ]; then
    while read -r GR GD; do
      if [ -n "$GD" ] && { [ "$GR" = all ] || [ "$GR" = "$ROLE" ]; }; then
        NIGHTLY_GEMM_MOUNTS=""; source $GD/mounts.env; MOUNTS="$MOUNTS $NIGHTLY_GEMM_MOUNTS"
      fi
    done < $RUN_DIR/NIGHTLY_GEMM
  fi
  if [ -f $RUN_DIR/NIGHTLY_EXTRA_MOUNTS ]; then MOUNTS="$MOUNTS $(grep -v '^#' $RUN_DIR/NIGHTLY_EXTRA_MOUNTS | tr '\n' ' ')"; fi
  # NIGHTLY_DECODE_MOUNTS: the same, decode nodes only (e.g. the amd_kernels checkout for ATOM_K3_AKR_MOE, R10).
  if [ "$ROLE" = decode ] && [ -f $RUN_DIR/NIGHTLY_DECODE_MOUNTS ]; then
    MOUNTS="$MOUNTS $(grep -v '^#' $RUN_DIR/NIGHTLY_DECODE_MOUNTS | tr '\n' ' ')"
  fi
  # NIGHTLY_AITER (optional): lines "<prefill|decode|all> <dir>"; each dir is an aiter overlay (driver/make_aiter_overlay.sh)
  # whose mounts.env defines AITER_EXTRA_MOUNTS, e.g. src/aiter-qr-rs-ag. Check it first with check_overlay_base.sh.
  if [ -f $RUN_DIR/NIGHTLY_AITER ]; then
    while read -r AR AD; do
      if [ -n "$AD" ] && { [ "$AR" = all ] || [ "$AR" = "$ROLE" ]; }; then
        AITER_EXTRA_MOUNTS=""; source $AD/mounts.env; MOUNTS="$MOUNTS $AITER_EXTRA_MOUNTS"
      fi
    done < $RUN_DIR/NIGHTLY_AITER
  fi
fi

NAME=$CPREFIX-$NODE
docker rm -f $NAME >/dev/null 2>&1 || true
echo "serve.sh: $NODE ($ROLE) on $MYIP image $IMG $(date -u +%FT%TZ)"
echo "argv: ${ARGV[*]}" > $RUN_DIR/$NODE/command.txt
docker run -d --name $NAME $COMMON $MOUNTS --env-file $ENVF --entrypoint bash $IMG \
  -c "cd / && { $PRE; } > /logs/pre.log 2>&1 && exec python3 -m atom.entrypoints.openai_server \"\$@\" > /logs/server.log 2>&1" \
  serve "${ARGV[@]}"
