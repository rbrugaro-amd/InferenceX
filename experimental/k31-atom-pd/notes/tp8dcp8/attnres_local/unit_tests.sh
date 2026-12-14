#!/bin/bash
# unit_tests.sh: plan item #9 (AttnRes on local rows) unit tests in the nightly1204 image, on a node (never the login
# node), mirroring validate/d0_unit_tests.sh. Runs the list on the attnres-local tree and on the row-tail tree it was cut
# from, so a failure already on the base reads as pre-existing. Needs idle GPUs (the *_gpu.py test uses one).
#   runner/q <role> attnres-unit < notes/tp8dcp8/attnres_local/unit_tests.sh          (~10 min)
# Env: NEW_TREE (default scratch/atom-k31-tp8-attnres-local), BASE (default src/atom-k31-tp8-rowtail-comm).
set -o pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
NEW_TREE=${NEW_TREE:-$W/scratch/atom-k31-tp8-attnres-local}; BASE=${BASE:-$W/src/atom-k31-tp8-rowtail-comm}
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_attnres-local-unit; mkdir -p $OUT
bash $DRV/prep_node.sh prefill 0 nightly1204 > $OUT/prep.log 2>&1 || { verdict $OUT attnres-unit FAIL "prep_node (see prep.log)"; exit 1; }
TESTS="tests/models/test_kimi_k3_row_tail_local_attn_res.py tests/model_ops/test_kimi_k3_attn_res_rows.py
  tests/model_ops/test_kimi_k3_attn_res_rows_gpu.py tests/models/test_kimi_k3_row_tail.py
  tests/model_ops/test_kimi_k3_attn_res_dispatch.py tests/model_ops/test_kimi_k3_attn_res_bank.py
  tests/model_ops/test_kimi_k3_attn_res_strided.py tests/model_ops/test_kimi_k3_norm_batch_invariance.py
  tests/distributed/test_tp_row_comm.py tests/test_envs.py tests/test_kimi_k3_dspark_gqa.py"
run_tests() {
  local tree=$1 name=$2; shift 2; local files=""
  for f in "$@"; do [ -e $tree/$f ] && files="$files $f"; done
  git -C $tree log -1 --format="$name %H %s" >> $OUT/SOURCES
  docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video --shm-size 32g \
    -v /shared_nfs:/shared_nfs -v $tree/atom:/app/ATOM/atom:ro -v $tree:/t:ro -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint bash $IMG_NIGHTLY -c "python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest >/dev/null 2>&1
      cd /t && timeout 3000 python3 -m pytest -q -p no:cacheprovider -rfE $files" > $OUT/$name.log 2>&1
  echo "$name rc=$?" >> $OUT/summary.txt
  tail -1 $OUT/$name.log >> $OUT/summary.txt
  grep -aE "^(FAILED|ERROR) " $OUT/$name.log | sed 's/ - .*//' | sort -u > $OUT/$name.failed
}
run_tests $NEW_TREE new $TESTS
run_tests $BASE base $TESTS
new=$(comm -23 $OUT/new.failed $OUT/base.failed | tr '\n' ' ')
if [ -z "$new" ]; then verdict $OUT attnres-unit PASS "new-tree failures all pre-existing ($(wc -l < $OUT/new.failed) total)"
else verdict $OUT attnres-unit FAIL "new: $new"; fi
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
