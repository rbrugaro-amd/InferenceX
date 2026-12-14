#!/bin/bash
# unit_job.sh <label> <tree>: on the node (runner s1, under runs/node190.lock), in the nightly image with <tree>/atom over
# /app/ATOM/atom and ext/amd-kernels on PYTHONPATH: pytest of the r4-dsa tests (CPU + GPU), black/ruff on the changed
# files, and combine_check.py on 8 GPUs (torchrun). Out: runs/<UTC>_dsa-unit-<label>/.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1; TREE=$2
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_dsa-unit-$LABEL; mkdir -p $OUT
TESTS="tests/models/test_kimi_k3_dsa_stream.py tests/models/test_kimi_k3_dsa_combine.py tests/models/test_kimi_k3_dspark_ctx_kv.py tests/models/test_kimi_k3_dspark_swa_gluon.py tests/test_dspark_draft.py tests/test_kimi_k3_dspark_gqa.py tests/models/test_kimi_k3_akr_moe.py"
LINT="atom/model_ops/kimi_k3/dsa_combine.py atom/model_ops/triton_dspark_ctx_kv.py atom/model_ops/indexer/indexer_forward.py atom/model_ops/attention_mla.py atom/model_ops/base_attention.py atom/models/kimi_k3/model.py atom/models/kimi_k3_dspark_gqa.py atom/models/dspark_draft.py atom/model_ops/attentions/dspark_block_attn.py atom/utils/envs.py tests/models/test_kimi_k3_dsa_stream.py tests/models/test_kimi_k3_dsa_combine.py tests/models/test_kimi_k3_dspark_ctx_kv.py tests/models/test_kimi_k3_dspark_swa_gluon.py tests/test_dspark_draft.py"
docker run --rm --name $CPREFIX-dsa-unit --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --shm-size 64g -v /shared_nfs:/shared_nfs -v $TREE/atom:/app/ATOM/atom:ro -v $TREE:/t:ro -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=$W/ext/amd-kernels --entrypoint bash $IMG_NIGHTLY -c "python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest >/dev/null 2>&1; pip install -q black ruff >/dev/null 2>&1
    cd /t && timeout 1500 python3 -m pytest -q -p no:cacheprovider -rfEs $TESTS ; echo pytest-rc=\$?
    python3 -m black --check --diff $LINT 2>&1 | tail -40; python3 -m ruff check --no-cache $LINT 2>&1 | tail -30
    cd /tmp && timeout 900 torchrun --nproc-per-node 8 $W/notes/tp8dcp8/dsa/combine_check.py 2>&1 | grep -v Warning | tail -40; echo combine-rc=\$?" \
  > $OUT/pytest.log 2>&1
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
echo "out: $OUT"; tail -60 $OUT/pytest.log
