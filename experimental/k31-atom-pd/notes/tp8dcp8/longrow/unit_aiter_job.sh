#!/bin/bash
# unit_aiter_job.sh <label> <overlay_dir> <test files (paths under the aiter worktree)> : pytest of aiter op_tests in the
# nightly image with an aiter overlay mounted, GPUs visible. Tests run from a copy under /app/aiter-test/op_tests so the
# image's (overlaid) aiter package is the one imported. Results: runs/<UTC>_k31-longrow-unit-<label>/pytest.log
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1; OV=$2; shift 2
WT=$W/src/aiter-topk-longrow
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_k31-longrow-unit-$LABEL; mkdir -p $OUT
bash $DRV/prep_node.sh decode 0 nightly1204 > $OUT/prep.log 2>&1 || { echo "prep_node failed"; cat $OUT/prep.log; exit 1; }
AITER_EXTRA_MOUNTS=""; source $OV/mounts.env
cp_cmd=""; for t in "$@"; do cp_cmd="$cp_cmd cp $WT/$t /app/aiter-test/$t;"; done
docker run --rm --name $CPREFIX-longrow-unit --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --shm-size 32g -v /shared_nfs:/shared_nfs $AITER_EXTRA_MOUNTS -e PYTHONDONTWRITEBYTECODE=1 ${UNIT_ENV:-} \
  --entrypoint bash $IMG_NIGHTLY -c "python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest >/dev/null 2>&1
    cd /app/aiter-test && $cp_cmd timeout 5000 python3 -m pytest -q -p no:cacheprovider -rfEs -x ${PYTEST_K:+-k \"$PYTEST_K\"} $* ; echo pytest-rc=\$?
    pip install -q black ruff >/dev/null 2>&1; cd $WT && python3 -m black --check --diff ${LINT_FILES:-} 2>&1 | tail -40; python3 -m ruff check --no-cache ${LINT_FILES:-} 2>&1 | tail -20" \
  > $OUT/pytest.log 2>&1
echo "out: $OUT"; tail -40 $OUT/pytest.log
