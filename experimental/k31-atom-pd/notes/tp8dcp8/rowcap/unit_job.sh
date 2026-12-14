#!/bin/bash
# unit_job.sh <label> <tree> <pytest files...>: pytest in the nightly image with <tree>/atom over /app/ATOM/atom
# (as the decode serve mounts it), GPUs visible. Results: runs/<UTC>_k31-rowcap-unit-<label>/.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1; TREE=$2; shift 2
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_k31-rowcap-unit-$LABEL; mkdir -p $OUT
bash $DRV/prep_node.sh decode 0 nightly1204 > $OUT/prep.log 2>&1 || { echo "prep_node failed"; cat $OUT/prep.log; exit 1; }
docker run --rm --name $CPREFIX-rowcap-unit -e K3_TWIN_DIAG -e K3_TWIN_LOG_DIR -e K3_TWIN_DEADLINE --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --shm-size 64g -v /shared_nfs:/shared_nfs -v $TREE/atom:/app/ATOM/atom:ro -v $TREE:/t:ro -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint bash $IMG_NIGHTLY -c "python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest >/dev/null 2>&1; pip install -q black ruff >/dev/null 2>&1
    cd /t && timeout 5000 python3 -m pytest -q -p no:cacheprovider -rfEs $* ; echo pytest-rc=\$?
    (python3 -m black --version && python3 -m ruff --version) 2>&1 | head -2
    python3 -m black --check --diff ${LINT_FILES:-} 2>&1 | tail -30; python3 -m ruff check --no-cache ${LINT_FILES:-} 2>&1 | tail -30" \
  > $OUT/pytest.log 2>&1
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
echo "out: $OUT"; tail -60 $OUT/pytest.log
