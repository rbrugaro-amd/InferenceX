#!/bin/bash
# Load + tag the endpoints-dspark decode image only (no GPU, no containers), same logic as prep_node.sh, so a later
# prep_node.sh decode run finds it in place. Low IO priority so a running benchmark on this node is not disturbed.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
docker info 2>/dev/null | grep -i "root dir"; df -h / | tail -1
ID=$(docker image inspect $IMG_DECODE --format '{{.Id}}' 2>/dev/null)
[ "$ID" = "$IMG_DECODE_ID" ] && { echo "already present"; exit 0; }
ID=$(docker image inspect $IMG_DECODE_SRC --format '{{.Id}}' 2>/dev/null)
if [ "$ID" != "$IMG_DECODE_ID" ]; then echo "loading $IMG_DECODE_TAR"; ionice -c3 nice -n 19 docker load -i $IMG_DECODE_TAR | tail -1; ID=$(docker image inspect $IMG_DECODE_SRC --format '{{.Id}}'); fi
[ "$ID" = "$IMG_DECODE_ID" ] || { echo "FATAL: $IMG_DECODE_SRC is $ID, expected $IMG_DECODE_ID"; exit 1; }
docker tag $ID $IMG_DECODE && echo "tagged $IMG_DECODE"
