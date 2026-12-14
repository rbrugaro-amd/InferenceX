#!/bin/bash
# lint_job.sh <tree> <out>: black --check --diff + ruff (full output) on the r4-dsa changed files, in the nightly image (CPU).
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
TREE=$1; OUT=$2
LINT="atom/model_ops/kimi_k3/dsa_combine.py atom/model_ops/triton_dspark_ctx_kv.py atom/model_ops/indexer/indexer_forward.py atom/model_ops/attention_mla.py atom/model_ops/base_attention.py atom/models/kimi_k3/model.py atom/models/kimi_k3_dspark_gqa.py atom/models/dspark_draft.py atom/model_ops/attentions/dspark_block_attn.py atom/utils/envs.py tests/models/test_kimi_k3_dsa_stream.py tests/models/test_kimi_k3_dsa_combine.py tests/models/test_kimi_k3_dspark_ctx_kv.py tests/models/test_kimi_k3_dspark_swa_gluon.py tests/test_dspark_draft.py"
docker run --rm --name $CPREFIX-dsa-lint -v $TREE:/t:ro --entrypoint bash $IMG_NIGHTLY -c "pip install -q black ruff >/dev/null 2>&1; cd /t; python3 -m black --version; python3 -m black --check --diff $LINT 2>&1; python3 -m ruff check --no-cache --output-format concise $LINT 2>&1" > $OUT 2>&1
echo "out: $OUT"; cat $OUT | tail -80
