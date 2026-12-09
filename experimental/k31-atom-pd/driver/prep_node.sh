#!/bin/bash
# prep_node.sh <prefill|decode> <prewarm 0|1>: make this host ready for its role. Loads the pinned image tar when the
# image is missing, checks its ID, tags it infx-*, verifies the decode overlays' base files, and requires idle GPUs.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
source $INFX_REPO/benchmarks/check_env.sh
ROLE=$1; PREWARM=$2; PROFILE=$3
check_env_vars ROLE PREWARM PROFILE

case $PROFILE:$ROLE in
  nightly1204:*) SRC=$IMG_NIGHTLY_REF; TAR=none; WANT=$IMG_NIGHTLY_ID; DST=$IMG_NIGHTLY ;;
  endpoints-dspark:prefill) SRC=$IMG_PREFILL_SRC; TAR=$IMG_PREFILL_TAR; WANT=$IMG_PREFILL_ID; DST=$IMG_PREFILL ;;
  endpoints-dspark:decode) SRC=$IMG_DECODE_SRC; TAR=$IMG_DECODE_TAR; WANT=$IMG_DECODE_ID; DST=$IMG_DECODE ;;
  endpoints:prefill) SRC=$IMG_PREFILL_SRC; TAR=$IMG_PREFILL_TAR; WANT=$IMG_PREFILL_ID; DST=$IMG_PREFILL ;;
  endpoints:decode) SRC=$IMG_DECODE_SRC; TAR=$IMG_DECODE_TAR; WANT=$IMG_DECODE_ID; DST=$IMG_DECODE ;;
  *) echo "prep_node.sh: unknown profile:role $PROFILE:$ROLE"; exit 2 ;;
esac
echo "prep_node: $(hostname) $ROLE $(date -u +%FT%TZ)"

busy=$(docker ps --format '{{.Names}}' | grep -v "^$CPREFIX-" | grep -vxF -f <(tr ' ' '\n' <<< "$IGNORED_CONTAINERS") || true)
[ -z "$busy" ] || { echo "REFUSING: foreign containers running: $busy"; exit 2; }
used=$(timeout 60 rocm-smi --showmeminfo vram | awk '/Used/{s+=$NF} END{printf "%d", s/2^30}')
echo "vram used: $used GiB over 8 GPUs"
[ "$used" -le 16 ] || { echo "REFUSING: GPUs hold $used GiB"; exit 2; }

ID=$(docker image inspect $DST --format '{{.Id}}' 2>/dev/null || true)
if [ "$ID" != "$WANT" ]; then
  ID=$(docker image inspect $SRC --format '{{.Id}}' 2>/dev/null || true)
  if [ "$ID" != "$WANT" ]; then
    if [ "$TAR" = none ]; then echo "pulling $SRC"; docker pull -q $SRC; else echo "loading $TAR"; docker load -i $TAR | tail -1; fi
    ID=$(docker image inspect $SRC --format '{{.Id}}')
  fi
  [ "$ID" = "$WANT" ] || { echo "FATAL: $SRC is $ID, expected $WANT"; exit 1; }
  docker tag $ID $DST
fi
echo "image $DST = $ID"

case $PROFILE:$ROLE in
  endpoints:prefill) BASES="$W/src/prefill-k31/BASE_MD5" ;;
  endpoints:decode) BASES="$W/src/decode-overlay/BASE_MD5 $W/src/aiter-fix/BASE_MD5" ;;
  endpoints-dspark:prefill) BASES="$W/src/overlay-k31-prefill-dspark/BASE_MD5" ;;
  endpoints-dspark:decode) BASES="$W/src/overlay-k31-decode-dspark/BASE_MD5 $W/src/aiter-fix/BASE_MD5" ;;
  *) BASES="" ;;
esac
for base in $BASES; do
  files=$(awk '$1!="new"{print $2}' $base | tr '\n' ' ')
  got=$(docker run --rm --entrypoint md5sum $DST $files)
  while read -r want f; do
    [ "$want" = new ] && continue
    [ "$(echo "$got" | awk -v f="$f" '$2==f{print $1}')" = "$want" ] || { echo "BASE MISMATCH $f ($base)"; exit 1; }
  done < $base
  echo "overlay base files match: $base"
done
if [ "$PREWARM" = 1 ]; then
  t0=$(date +%s)
  find $MODEL_PATH -name '*.safetensors' -print0 | xargs -0 -P 16 -n 4 cat > /dev/null
  echo "prewarmed $MODEL_PATH in $(( $(date +%s) - t0 )) s"
fi
echo "prep_node: OK"
