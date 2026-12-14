#!/bin/bash
# unit_job.sh <label> <tree> "<tests>" "<lint files>" [torchrun script]: on node 189 (runner x0), in the nightly image
# with <tree>/atom over /app/ATOM/atom, <tree> at /t and ext/amd-kernels on PYTHONPATH: pytest of <tests>, black/ruff on
# <lint files>, and an optional 8-GPU torchrun script. Out: runs/<UTC>_kda-unit-<label>/pytest.log.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1; TREE=$2; TESTS=$3; LINT=$4; TR=${5:-}
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_kda-unit-$LABEL; mkdir -p $OUT
docker run --rm --name $CPREFIX-kda-unit-$LABEL --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --shm-size 64g -v /shared_nfs:/shared_nfs -v $TREE/atom:/app/ATOM/atom:ro -v $TREE:/t:ro -v $OUT:/r -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONPATH=$W/ext/amd-kernels:/t --entrypoint bash $IMG_NIGHTLY -c "python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest >/dev/null 2>&1; pip install -q black ruff >/dev/null 2>&1
    cd /t && timeout 1800 python3 -m pytest -q -p no:cacheprovider -rfEs $TESTS ; echo pytest-rc=\$?
    [ -n \"$LINT\" ] && { python3 -m black --check --diff $LINT 2>&1 | tail -40; python3 -m ruff check --no-cache $LINT 2>&1 | tail -30; }
    if [ -n \"$TR\" ]; then cd /tmp && timeout 900 torchrun --nproc-per-node 8 $TR > /r/torchrun.log 2>&1; echo torchrun-rc=\$?; grep -v Warning /r/torchrun.log | grep -E 'rank 0|PASS|FAIL|MISS|Error|error:' | head -80; fi" \
  > $OUT/pytest.log 2>&1
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
echo "out: $OUT"; tail -80 $OUT/pytest.log
