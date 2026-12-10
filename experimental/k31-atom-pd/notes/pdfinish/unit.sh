#!/bin/bash
# unit.sh [tree]: CPU unit tests + black/ruff for the pd-finish branch, in the nightly image (no GPU).
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
t=${1:-$W/src/atom-k31-tp8-pd-finish}
F=${TESTS:-"tests/test_step_profile.py tests/test_envs.py tests/test_engine_core_kv_wait.py tests/test_engine_core_idle_wait.py tests/test_mooncake_block_runs.py tests/test_mooncake_notify_bind.py tests/test_mooncake_rail_address.py tests/test_mooncake_rail_engine_pool.py tests/test_pd_producer_config.py"}
L=${LINT:-"atom/model_engine/step_profile.py atom/model_engine/engine_core.py atom/model_engine/model_runner.py atom/kv_transfer/disaggregation/mooncake/mooncake_connector.py atom/utils/envs.py tests/test_step_profile.py"}
docker ps --format '{{.Names}} {{.Image}}'
docker run --rm --network host --ipc host --shm-size 8g -e HIP_VISIBLE_DEVICES= \
  -v /shared_nfs:/shared_nfs -v $t/atom:/app/ATOM/atom:ro -v $t:/t:ro -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint bash $IMG_NIGHTLY -c "python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest >/dev/null 2>&1
    cd /t && timeout 900 python3 -m pytest -q -p no:cacheprovider -rfE $F 2>&1 | tail -15
    echo '=== with ATOM_STEP_PROFILE=1'; ATOM_STEP_PROFILE=1 timeout 600 python3 -m pytest -q -p no:cacheprovider -rfE $F 2>&1 | tail -6
    pip install -q black ruff >/dev/null 2>&1; black --check $L 2>&1 | tail -4; RUFF_CACHE_DIR=/tmp/rc ruff check $L 2>&1 | tail -6"
