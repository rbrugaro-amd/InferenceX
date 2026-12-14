#!/bin/bash
# unit_all.sh <label> <tree>: node 189 (runner x0): the r5-kda unit tests + lint (unit_job.sh), the 8-GPU fused
# all-reduce + AttnRes check (attnres_check.py), and the fused KDA kernel microbench (kda_bench.py), in a row.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1; TREE=$2; K=$W/notes/tp8dcp8/kda
TESTS="tests/model_ops/test_replayssm_kda_onorm_gpu.py tests/model_ops/test_replayssm_kda_fused_gpu.py tests/models/test_kimi_k3_kda_decode_fused.py tests/models/test_kimi_k3_akr_attnres.py tests/models/test_kimi_k3_akr_moe.py"
LINT="atom/model_ops/fla_ops/replayssm.py atom/models/kimi_k3/model.py atom/models/kimi_k3/akr_attnres.py atom/utils/envs.py tests/model_ops/test_replayssm_kda_onorm_gpu.py tests/models/test_kimi_k3_kda_decode_fused.py tests/models/test_kimi_k3_akr_attnres.py"
bash $K/unit_job.sh $LABEL $TREE "$TESTS" "$LINT" $K/attnres_check.py
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_kda-bench-$LABEL; mkdir -p $OUT
docker run --rm --name $CPREFIX-kda-mb-$LABEL --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --shm-size 16g -v /shared_nfs:/shared_nfs -v $TREE/atom:/app/ATOM/atom:ro -e PYTHONDONTWRITEBYTECODE=1 -e HIP_VISIBLE_DEVICES=0 \
  --entrypoint bash $IMG_NIGHTLY -c "cd /tmp && timeout 900 python3 $K/kda_bench.py" > $OUT/kda_bench.log 2>&1
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
echo "bench out: $OUT"; tail -20 $OUT/kda_bench.log
