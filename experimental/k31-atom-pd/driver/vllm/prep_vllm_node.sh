#!/bin/bash
# prep_vllm_node.sh [pull-only]: on a node (runner job). Makes the host ready for the vLLM reproduction:
#  1. refuses if foreign containers run or the GPUs hold memory (as driver/prep_node.sh);
#  2. pulls the reference image by digest when missing and tags it $VLLM_IMG (no retagging of anything else);
#  3. host preparation of the reference's mi355x-amds setup hook for KV_OFFLOADING=dram: sync + drop the clean page
#     cache. Without root here: posix_fadvise(DONTNEED) on the weights and image tars, then a best-effort
#     "echo 1 > /proc/sys/vm/drop_caches" in a --privileged container (the cluster's docker authz may refuse it);
#  4. prints host memory, THP mode and the RDMA devices.
# "pull-only": steps 1-2 without the GPU-idle refusal (image pre-pull while nothing else runs).
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/vllm/vllm.env
MODE=${1:-full}
echo "prep_vllm_node: $(hostname) $(ip -4 -br addr show $NIC | awk '{print $3}') $MODE $(date -u +%FT%TZ)"

busy=$(docker ps --format '{{.Names}}' | grep -v "^$CPREFIX-" | grep -vxF -f <(tr ' ' '\n' <<< "$IGNORED_CONTAINERS") || true)
[ -z "$busy" ] || { echo "REFUSING: foreign containers running: $busy"; exit 2; }
ours=$(docker ps --format '{{.Names}}' | grep "^$CPREFIX-" || true)
if [ "$MODE" = full ]; then
  [ -z "$ours" ] || { echo "REFUSING: infx containers still running (stop the previous run first): $ours"; exit 2; }
  used=$(timeout 60 rocm-smi --showmeminfo vram | awk '/Used/{s+=$NF} END{printf "%d", s/2^30}')
  echo "vram used: $used GiB over 8 GPUs"
  [ "$used" -le 16 ] || { echo "REFUSING: GPUs hold $used GiB"; exit 2; }
fi

have() { docker image inspect --format '{{join .RepoDigests " "}}' "$1" 2>/dev/null | tr ' ' '\n' | grep -q "@$VLLM_IMG_DIGEST$"; }
if ! have $VLLM_IMG; then
  if ! have $VLLM_IMG_PULL; then
    t0=$(date +%s); echo "pulling $VLLM_IMG_PULL"
    docker pull -q $VLLM_IMG_PULL
    echo "pulled in $(( $(date +%s) - t0 )) s"
  fi
  docker tag $(docker image inspect --format '{{.Id}}' $VLLM_IMG_PULL) $VLLM_IMG
fi
have $VLLM_IMG || { echo "FATAL: $VLLM_IMG does not carry $VLLM_IMG_DIGEST"; exit 1; }
echo "image $VLLM_IMG = $(docker image inspect --format '{{.Id}} {{.Size}}' $VLLM_IMG)"
[ "$MODE" = full ] || { echo "prep_vllm_node: OK ($MODE)"; exit 0; }

snap() { echo "== $1"; grep -E '^(MemTotal|MemFree|MemAvailable|Cached|HugePages_Total|HugePages_Free|AnonHugePages):' /proc/meminfo | tr -s ' ' | tr '\n' ';'; echo; grep -h ' MemFree:' /sys/devices/system/node/node*/meminfo | tr -s ' '; }
snap "host memory before preparation"
sync
python3 - <<'PY'
import glob, os
n = 0
for f in glob.glob("/shared_nfs/huggingface_models/Kimi-K3.1-Pro/*.safetensors") + glob.glob("/shared_nfs/huggingface_models/Kimi-K3.1-Pro-DSpark/*.safetensors") + glob.glob("/shared_nfs/rbrugaro/n7_images/*.tar"):
    fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd); n += 1
print("fadvise DONTNEED on", n, "files")
PY
docker run --rm --privileged --entrypoint bash $VLLM_IMG -c 'sync; echo 1 > /proc/sys/vm/drop_caches && echo "drop_caches=1 done"' 2>&1 | tail -1 || echo "drop_caches: privileged container refused (fadvise eviction only)"
snap "host memory after preparation (KV_OFFLOADING=dram)"
echo "THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled) defrag: $(cat /sys/kernel/mm/transparent_hugepage/defrag)"
echo "memlock: $(ulimit -l); /dev/shm: $(df -h /dev/shm | tail -1)"
for d in /sys/class/infiniband/*; do printf '%s numa=%s %s\n' $(basename $d) $(cat $d/device/numa_node 2>/dev/null) "$(cat $d/ports/1/state 2>/dev/null)"; done
echo "prep_vllm_node: OK"
