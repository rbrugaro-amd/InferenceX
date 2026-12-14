#!/bin/bash
# front_variants.sh: plan item #8 microbench (one 8-GPU node, ~2 min): replicated vs local router/latent front and its gather variants
# (one [T,4480] gather + split copies, two gathers, merged GEMM) per row-tail backend. runner/q s0 <name> < this file.
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
TREE=$W/src/atom-k31-tp8-router-local; OVL=$AITER_QR_RS_AG
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_router-local-variants; mkdir -p $OUT
bash $DRV/prep_node.sh prefill 0 nightly1204 > $OUT/prep.log 2>&1 || exit 1
AITER_EXTRA_MOUNTS=""; source $OVL/mounts.env
docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video --shm-size 64g \
  -v /shared_nfs:/shared_nfs $AITER_EXTRA_MOUNTS -v $TREE/atom:/app/ATOM/atom:ro -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint bash $IMG_NIGHTLY -c "unset AITER_FLY_RS_AG; cd /tmp && timeout 900 torchrun --nproc-per-node 8 $W/notes/tp8dcp8/router_local/front_variants.py 2>&1 | grep -v '^\[' " > $OUT/run.log 2>&1
echo rc=$? >> $OUT/run.log
