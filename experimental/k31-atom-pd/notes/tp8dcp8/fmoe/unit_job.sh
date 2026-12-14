#!/bin/bash
# unit_job.sh <label> <tree> <pytest files...>: pytest in the nightly image with <tree>/atom over /app/ATOM/atom and the
# amd_kernels checkout (ext/amd-kernels) on PYTHONPATH, GPUs visible; black/ruff on LINT_FILES. Out: runs/<UTC>_fmoe-unit-<label>/.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1; TREE=$2; shift 2
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_fmoe-unit-$LABEL; mkdir -p $OUT
docker run --rm --name $CPREFIX-fmoe-unit --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --shm-size 64g -v /shared_nfs:/shared_nfs -v $TREE/atom:/app/ATOM/atom:ro -v $TREE:/t:ro -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=$W/ext/amd-kernels --entrypoint bash $IMG_NIGHTLY -c "python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest >/dev/null 2>&1; pip install -q black ruff >/dev/null 2>&1
    cd /t && timeout 3000 python3 -m pytest -q -p no:cacheprovider -rfEs $* ; echo pytest-rc=\$?
    python3 -m black --check --diff ${LINT_FILES:-} 2>&1 | tail -30; python3 -m ruff check --no-cache ${LINT_FILES:-} 2>&1 | tail -30" \
  > $OUT/pytest.log 2>&1
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
echo "out: $OUT"; tail -40 $OUT/pytest.log
