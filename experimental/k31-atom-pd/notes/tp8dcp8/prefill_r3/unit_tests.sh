#!/bin/bash
# unit_tests.sh: prefill r3 (infx/k31-tp8dcp8-prefill-r3 = router-local #8 + step-prof + attnres-local #9) unit tests on ONE
# 8-GPU node, nightly1204 image + aiter overlay src/aiter-qr-rs-ag, ~10 min. Only when the runner is idle:
#   ls runner/queue-s0 | grep -E "running|\.sh$" || runner/q s0 r3-unit < notes/tp8dcp8/prefill_r3/unit_tests.sh
# CPU: the union of both branches' test lists (+ tests/test_step_profile.py) on r3 and on the base cf934a683
# (src/atom-k31-tp8-rowtail-comm, files that exist there), so a base failure reads as pre-existing.
# GPU: test_kimi_k3_row_tail_local_front_gpu.py (#8), test_kimi_k3_attn_res_rows_gpu.py (#9), test_tp_row_comm_gpu.py.
# Results: runs/<UTC>_prefill-r3-unit/. Pass: no new CPU failure vs base, the three GPU tests pass.
set -o pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
TREE=${TREE:-$W/src/atom-k31-tp8-prefill-r3}
BASE=${BASE:-$W/src/atom-k31-tp8-rowtail-comm}
OVL=${OVL:-$AITER_QR_RS_AG}
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_prefill-r3-unit; mkdir -p $OUT
bash $DRV/prep_node.sh prefill 0 nightly1204 > $OUT/prep.log 2>&1 || { verdict $OUT r3-unit FAIL "prep_node"; exit 1; }
bash $DRV/check_overlay_base.sh $IMG_NIGHTLY $OVL > $OUT/overlay_base.log 2>&1 || { verdict $OUT r3-unit FAIL "overlay base"; exit 1; }
{ git -C $TREE log -1 --format='atom %H %s'; git -C $BASE log -1 --format='base %H %s'; echo "aiter overlay $(cat $OVL/SOURCE_COMMIT)"; } > $OUT/SOURCES
CPU_TESTS="tests/models/test_kimi_k3_row_tail.py tests/models/test_kimi_k3_row_tail_local_attn_res.py
  tests/model_ops/test_kimi_k3_attn_res_rows.py tests/model_ops/test_kimi_k3_attn_res_dispatch.py
  tests/model_ops/test_kimi_k3_attn_res_bank.py tests/model_ops/test_kimi_k3_attn_res_strided.py
  tests/model_ops/test_kimi_k3_norm_batch_invariance.py tests/distributed/test_tp_row_comm.py tests/test_envs.py
  tests/test_kimi_k3_dspark_gqa.py tests/test_step_profile.py"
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
existing() { local f out=""; for f in $CPU_TESTS; do [ -e $1/$f ] && out="$out $f"; done; echo $out; }
run $TREE cpu-r3 "timeout 1800 python3 -m pytest -q -p no:cacheprovider -rfE $(existing $TREE)"
run $BASE cpu-base "timeout 1800 python3 -m pytest -q -p no:cacheprovider -rfE $(existing $BASE)"
run $TREE gpu-front "timeout 1800 python3 -m pytest -q -s -p no:cacheprovider -rfE tests/models/test_kimi_k3_row_tail_local_front_gpu.py"
run $TREE gpu-attnres "timeout 1800 python3 -m pytest -q -p no:cacheprovider -rfE tests/model_ops/test_kimi_k3_attn_res_rows_gpu.py"
run $TREE gpu-comm "ATOM_ROW_TAIL_GPU_REQUIRE=ca,fly timeout 2400 python3 -m pytest -q -s -p no:cacheprovider -rfE tests/distributed/test_tp_row_comm_gpu.py"
new=$(comm -23 $OUT/cpu-r3.failed $OUT/cpu-base.failed | tr '\n' ' ')
if [ -z "$new" ]; then verdict $OUT r3-cpu PASS "no new failure ($(wc -l < $OUT/cpu-r3.failed) total)"
else verdict $OUT r3-cpu FAIL "new: $new"; fi
for t in gpu-front gpu-attnres gpu-comm; do
  if grep -q "^$t rc=0" $OUT/summary.txt; then verdict $OUT r3-$t PASS "$(tail -1 $OUT/$t.log)"
  else verdict $OUT r3-$t FAIL "$(tail -1 $OUT/$t.log)"; fi
done
grep -a " via " $OUT/gpu-front.log | grep "T=" > $OUT/front_numbers.txt || true
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
