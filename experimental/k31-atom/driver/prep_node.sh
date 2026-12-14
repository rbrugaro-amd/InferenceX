#!/bin/bash
# prep_node.sh <image> <prewarm 0|1>: pull the image if missing, require idle GPUs, optionally page the weights in.
set -eo pipefail
source "$SITE_ENV"
source $INFX_REPO/benchmarks/check_env.sh
IMAGE=$1; PREWARM=$2
check_env_vars IMAGE PREWARM
echo "prep_node: $(hostname) $(date -u +%FT%TZ)"

busy=$(docker ps --format '{{.Names}}' | grep -v "^$CPREFIX-" | grep -vxF -f <(tr ' ' '\n' <<< "$IGNORED_CONTAINERS") || true)
[ -z "$busy" ] || { echo "REFUSING: foreign containers running: $busy"; exit 2; }
# A container that was just removed can hold its VRAM for a few minutes while the driver tears it down.
for i in $(seq 30); do
  used=$(timeout 60 rocm-smi --showmeminfo vram | awk '/Used/{s+=$NF} END{printf "%d", s/2^30}')
  [ "$used" -le 16 ] && break
  sleep 10
done
echo "vram used: $used GiB over 8 GPUs"
[ "$used" -le 16 ] || { echo "REFUSING: GPUs hold $used GiB"; exit 2; }

docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull -q "$IMAGE"
echo "image $IMAGE = $(docker image inspect --format '{{.Id}}' "$IMAGE")"
if [ "$PREWARM" = 1 ]; then
  t0=$(date +%s)
  find $MODEL_PATH -name '*.safetensors' -print0 | xargs -0 -P 16 -n 4 cat > /dev/null
  echo "prewarmed $MODEL_PATH in $(( $(date +%s) - t0 )) s"
fi
echo "prep_node: OK"
