#!/bin/bash
# r4_unit.sh: prefill r4 (infx/k31-tp8dcp8-prefill-r4 = prefill-r3 b3c7230e6 + the pd-finish commits) unit tests on ONE node,
# nightly1204 image + aiter overlay src/aiter-qr-rs-ag, derived from notes/tp8dcp8/prefill_r3/unit_tests.sh.
# CPU: the union of r3's list and the pd-finish list (every tests/ file on producer / defer / state slots, plus the new
# ones), on r4 and on r3 (BASE), so a failure already on r3 reads as pre-existing.
# GPU: r3's three GPU tests + tests/test_replayssm_host_prefill_park.py + tests/test_kda_host_cu_seqlens.py.
set -o pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
TREE=${TREE:-$W/src/atom-k31-tp8-prefill-r4}
BASE=${BASE:-$W/src/atom-k31-tp8-prefill-r3}
OVL=${OVL:-$AITER_QR_RS_AG}
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_prefill-r4-unit; mkdir -p $OUT
bash $DRV/prep_node.sh prefill 0 nightly1204 > $OUT/prep.log 2>&1 || { verdict $OUT r4-unit FAIL "prep_node"; exit 1; }
bash $DRV/check_overlay_base.sh $IMG_NIGHTLY $OVL > $OUT/overlay_base.log 2>&1 || { verdict $OUT r4-unit FAIL "overlay base"; exit 1; }
{ git -C $TREE log -1 --format='atom %H %s'; git -C $BASE log -1 --format='base %H %s'; echo "aiter overlay $(cat $OVL/SOURCE_COMMIT)"; } > $OUT/SOURCES
R3_TESTS="tests/models/test_kimi_k3_row_tail.py tests/models/test_kimi_k3_row_tail_local_attn_res.py
  tests/model_ops/test_kimi_k3_attn_res_rows.py tests/model_ops/test_kimi_k3_attn_res_dispatch.py
  tests/model_ops/test_kimi_k3_attn_res_bank.py tests/model_ops/test_kimi_k3_attn_res_strided.py
  tests/model_ops/test_kimi_k3_norm_batch_invariance.py tests/distributed/test_tp_row_comm.py tests/test_envs.py
  tests/test_kimi_k3_dspark_gqa.py tests/test_step_profile.py"
PDF_TESTS=$(cd $TREE && { grep -lE "producer|defers_output|deferred_status|state_transfer_slots|is_deferred_out|_inflight_token_block|pp_inflight" tests/*.py; \
  echo tests/test_pd_producer_defer_output.py tests/test_attn_family.py tests/test_output_transfer_runner.py; } | tr ' ' '\n' | grep -vE "gpu_e2e|_gpu\.py" | sort -u | tr '\n' ' ')
CPU_TESTS="$R3_TESTS $PDF_TESTS"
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
run $TREE cpu-r4 "HIP_VISIBLE_DEVICES= timeout 2400 python3 -m pytest -q -p no:cacheprovider -rfE $(existing $TREE)"
run $BASE cpu-r3 "HIP_VISIBLE_DEVICES= timeout 2400 python3 -m pytest -q -p no:cacheprovider -rfE $(existing $BASE)"
run $TREE gpu-pdfinish "HIP_VISIBLE_DEVICES=0 timeout 900 python3 -m pytest -q -p no:cacheprovider -rfE tests/test_replayssm_host_prefill_park.py tests/test_kda_host_cu_seqlens.py"
run $TREE gpu-front "timeout 1800 python3 -m pytest -q -s -p no:cacheprovider -rfE tests/models/test_kimi_k3_row_tail_local_front_gpu.py"
run $TREE gpu-attnres "timeout 1800 python3 -m pytest -q -p no:cacheprovider -rfE tests/model_ops/test_kimi_k3_attn_res_rows_gpu.py"
run $TREE gpu-comm "ATOM_ROW_TAIL_GPU_REQUIRE=ca,fly timeout 2400 python3 -m pytest -q -s -p no:cacheprovider -rfE tests/distributed/test_tp_row_comm_gpu.py"
new=$(comm -23 $OUT/cpu-r4.failed $OUT/cpu-r3.failed | tr '\n' ' ')
if [ -z "$new" ]; then verdict $OUT r4-cpu PASS "no new failure vs r3 ($(wc -l < $OUT/cpu-r4.failed) total)"
else verdict $OUT r4-cpu FAIL "new: $new"; fi
for t in gpu-pdfinish gpu-front gpu-attnres gpu-comm; do
  if grep -q "^$t rc=0" $OUT/summary.txt; then verdict $OUT r4-$t PASS "$(tail -1 $OUT/$t.log)"
  else verdict $OUT r4-$t FAIL "$(tail -1 $OUT/$t.log)"; fi
done
L=$(cd $TREE && git diff --name-only infx/k31-tp8dcp8-prefill-r3 HEAD -- '*.py' | tr '\n' ' ')
docker run --rm -v $TREE:/t:ro --entrypoint bash $IMG_NIGHTLY -c "pip install -q black ruff >/dev/null 2>&1; cd /t && black --check $L 2>&1 | tail -2; RUFF_CACHE_DIR=/tmp/rc ruff check $L 2>&1 | tail -3" > $OUT/lint.log 2>&1
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
docker ps --format '{{.Names}}' > $OUT/containers_after.txt
