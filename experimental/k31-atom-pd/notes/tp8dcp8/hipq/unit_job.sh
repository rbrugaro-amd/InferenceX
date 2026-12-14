#!/bin/bash
# unit_job.sh <label> <tree>: on the node (runner dA), CPU-only, in the nightly image with <tree> mounted: pytest of the
# #2604 port's tests (+ test_envs.py), black/ruff on the changed files. Out: runs/<UTC>_hipq-unit-<label>/.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1; TREE=$2
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_hipq-unit-$LABEL; mkdir -p $OUT
TESTS="tests/test_high_priority_compute_stream.py tests/test_envs.py"
LINT="atom/model_engine/compute_stream.py atom/model_engine/model_runner.py atom/utils/envs.py atom/kv_transfer/disaggregation/mooncake/mooncake_connector.py tests/test_high_priority_compute_stream.py tests/test_envs.py"
docker run --rm --name $CPREFIX-hipq-unit --network host --shm-size 8g -v $TREE:/t:ro -e PYTHONDONTWRITEBYTECODE=1 \
  -e CUDA_VISIBLE_DEVICES= -e HIP_VISIBLE_DEVICES= --entrypoint bash $IMG_NIGHTLY -c "
    python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest >/dev/null 2>&1; pip install -q black ruff >/dev/null 2>&1
    cp -r /t /tmp/t && cd /tmp/t
    timeout 900 python3 -m pytest -q -p no:cacheprovider -rfEs $TESTS; echo pytest-rc=\$?
    (python3 -m black --version && python3 -m black --check --diff $LINT) 2>&1 | tail -30
    (python3 -m ruff --version && python3 -m ruff check --no-cache $LINT) 2>&1 | tail -20" > $OUT/pytest.log 2>&1
echo "out: $OUT"; tail -40 $OUT/pytest.log
