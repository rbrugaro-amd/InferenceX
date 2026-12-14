#!/bin/bash
# unit_tests.sh: plan item #8 (router gate + latent down on local rows, ATOM_K3_ROW_TAIL_LOCAL_FRONT) unit tests on ONE
# 8-GPU node, in the nightly1204 image with the aiter overlay src/aiter-qr-rs-ag (as the row-tail A/B serves), ~15 min.
#   runner/q s0 router-local-unit < notes/tp8dcp8/router_local/unit_tests.sh
# 1. CPU tests (row tail, tp_row_comm, envs) on the router-local tree and on the row-tail tree it was cut from (cf934a683),
#    so a failure already on the base reads as pre-existing.
# 2. GPU: tests/models/test_kimi_k3_row_tail_local_front_gpu.py (local vs replicated front per backend, numerics + timing)
#    and tests/distributed/test_tp_row_comm_gpu.py (the backends, unchanged by this branch).
# Results: runs/<UTC>_router-local-unit/. Pass: no new CPU failure vs base, both GPU tests pass.
set -o pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
TREE=${TREE:-$W/src/atom-k31-tp8-router-local}
BASE=${BASE:-$W/src/atom-k31-tp8-rowtail-comm}
OVL=${OVL:-$AITER_QR_RS_AG}
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_router-local-unit; mkdir -p $OUT
bash $DRV/prep_node.sh prefill 0 nightly1204 > $OUT/prep.log 2>&1 || { verdict $OUT router-local-unit FAIL "prep_node"; exit 1; }
bash $DRV/check_overlay_base.sh $IMG_NIGHTLY $OVL > $OUT/overlay_base.log 2>&1 || { verdict $OUT router-local-unit FAIL "overlay base"; exit 1; }
{ git -C $TREE log -1 --format='atom %H %s'; git -C $BASE log -1 --format='base %H %s'; echo "aiter overlay $(cat $OVL/SOURCE_COMMIT)"; } > $OUT/SOURCES
CPU_TESTS="tests/models/test_kimi_k3_row_tail.py tests/distributed/test_tp_row_comm.py tests/test_envs.py"
AITER_EXTRA_MOUNTS=""; source $OVL/mounts.env
run() {  # run <tree> <name> <cmd>
  docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video --shm-size 64g \
    --cap-add SYS_PTRACE --security-opt seccomp=unconfined -v /shared_nfs:/shared_nfs $AITER_EXTRA_MOUNTS \
    -v $1/atom:/app/ATOM/atom:ro -v $1:/t:ro -e PYTHONDONTWRITEBYTECODE=1 --entrypoint bash $IMG_NIGHTLY -c "
unset AITER_FLY_RS_AG
python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest >/dev/null 2>&1
cd /t && $3" > $OUT/$2.log 2>&1
  echo "$2 rc=$?" >> $OUT/summary.txt
  grep -aE "^(FAILED|ERROR) " $OUT/$2.log | sed 's/ - .*//' | sort -u > $OUT/$2.failed
  tail -1 $OUT/$2.log >> $OUT/summary.txt
}
run $TREE cpu-new "timeout 1500 python3 -m pytest -q -p no:cacheprovider -rfE $CPU_TESTS"
run $BASE cpu-base "timeout 1500 python3 -m pytest -q -p no:cacheprovider -rfE $CPU_TESTS"
run $TREE gpu-front "timeout 1800 python3 -m pytest -q -s -p no:cacheprovider -rfE tests/models/test_kimi_k3_row_tail_local_front_gpu.py"
run $TREE gpu-comm "ATOM_ROW_TAIL_GPU_REQUIRE=ca,fly timeout 2400 python3 -m pytest -q -s -p no:cacheprovider -rfE tests/distributed/test_tp_row_comm_gpu.py"
new=$(comm -23 $OUT/cpu-new.failed $OUT/cpu-base.failed | tr '\n' ' ')
if [ -z "$new" ]; then verdict $OUT router-local-cpu PASS "no new failure ($(wc -l < $OUT/cpu-new.failed) total)"
else verdict $OUT router-local-cpu FAIL "new: $new"; fi
for t in gpu-front gpu-comm; do
  if grep -q "^$t rc=0" $OUT/summary.txt; then verdict $OUT router-local-$t PASS "$(tail -1 $OUT/$t.log)"
  else verdict $OUT router-local-$t FAIL "$(tail -1 $OUT/$t.log)"; fi
done
grep -a "via" $OUT/gpu-front.log > $OUT/front_numbers.txt || true
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
