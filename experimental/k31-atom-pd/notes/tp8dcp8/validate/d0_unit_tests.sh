#!/bin/bash
# D0 (plan section 2 D): CPU/GPU unit tests of the r2 trees in the nightly1204 image, on a node (never the login node).
# Queue: runner/q <role> d0-unit < notes/tp8dcp8/validate/d0_unit_tests.sh      (~0.3 h, 1 node, needs idle GPUs)
# Each list runs on its r2 tree and, for the files that exist there, on the tree it was cut from (prefill: 2316b3a7a,
# decode: 7f5d7675e), so a failure that is already on the base reads as pre-existing. Results: runs/<UTC>_d0-unit-tests/.
# Pass: every r2 failure is also a base failure (VERDICT line).
set -o pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_d0-unit-tests; mkdir -p $OUT
bash $DRV/prep_node.sh prefill 0 nightly1204 > $OUT/prep.log 2>&1 || { verdict $OUT d0 FAIL "prep_node (see prep.log)"; exit 1; }
PREFILL_TESTS="tests/test_scheduler_waiting_order.py tests/test_prefill_delayer.py
  tests/test_dense_bulk_block_ids.py
  tests/test_dcp_prefill_filter_interpret.py tests/test_dcp_sparse_filter.py tests/test_dcp_sparse_prefill_kv.py
  tests/test_dcp_topk.py tests/test_indexer_exchange_context.py tests/models/test_kimi_k3_indexer_overlap.py
  tests/test_mla_sparse_prefill_dense_meta.py
  tests/test_offload_stream_priority.py tests/test_offload_transfer_timing.py
  tests/test_state_offload_supersede.py tests/test_state_offload_index.py
  tests/test_page_unit_checkpoint.py tests/test_state_checkpoint.py tests/test_block_manager.py tests/test_scheduler.py
  tests/test_lmcache_offload_connector.py tests/test_dense_offload_connector.py tests/test_mooncake_store_state_tier.py
  tests/test_offload_shell.py tests/test_kv_aggregator.py
  tests/distributed/test_tp_row_comm.py tests/models/test_kimi_k3_row_tail.py"
DECODE_TESTS="tests/model_ops/test_sparse_mla_decode_plan.py tests/test_sparse_mla_plan_dispatch.py tests/test_dcp_merge_ops.py
  tests/test_mla_decode_min_heads.py tests/models/test_kimi_k3_kda_decode_fused.py tests/model_ops/test_replayssm_kda_fused_gpu.py
  tests/test_worker_direct_push.py tests/test_collective_rpc_transport.py tests/test_disagg_types.py tests/test_engine_idle_gil.py
  tests/test_gpu_metrics.py tests/test_offload_load_event_wait.py tests/test_offload_shell.py tests/test_dense_offload_connector.py
  tests/test_lmcache_offload_connector.py tests/test_lmcache_mp_builder_views.py tests/test_mooncake_store_offload.py
  tests/models/test_kimi_k3_mono_config_refusal.py tests/models/test_kimi_k3_mono_dense_bind.py
  tests/models/test_kimi_k3_mono_build_plan.py tests/models/test_kimi_k3_mono_mla_k2.py tests/models/test_kimi_k3_mono_layouts.py
  tests/models/test_kimi_k3_mono_fp16_state_twin.py tests/test_mono_gemv_w8.py tests/test_mono_plan.py tests/test_pd_mla_landing.py"
# run_tests <tree> <name> <files...>: pytest in the image with <tree>/atom over /app/ATOM/atom (as serve.sh mounts it).
run_tests() {
  local tree=$1 name=$2; shift 2; local files=""
  for f in "$@"; do [ -e $tree/$f ] && files="$files $f"; done
  [ -n "$files" ] || { echo "no files" > $OUT/$name.log; return 0; }
  docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video --shm-size 32g \
    -v /shared_nfs:/shared_nfs -v $tree/atom:/app/ATOM/atom:ro -v $tree:/t:ro -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint bash $IMG_NIGHTLY -c "python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest >/dev/null 2>&1
      cd /t && timeout 3000 python3 -m pytest -q -p no:cacheprovider -rfE $files" > $OUT/$name.log 2>&1
  echo "$name rc=$?" >> $OUT/summary.txt
  grep -aE "^(FAILED|ERROR) " $OUT/$name.log | sed 's/ - .*//' | sort -u > $OUT/$name.failed
}
run_tests $PREFILL_R2 prefill-r2 $PREFILL_TESTS
run_tests $BASE_TREE prefill-base $PREFILL_TESTS
run_tests $DECODE_R2 decode-r2 $DECODE_TESTS
run_tests $MONO_TREE decode-base $DECODE_TESTS
for t in prefill decode; do
  tail -1 $OUT/$t-r2.log >> $OUT/summary.txt
  new=$(comm -23 $OUT/$t-r2.failed $OUT/$t-base.failed | tr '\n' ' ')
  if [ -z "$new" ]; then verdict $OUT d0-$t PASS "r2 failures all pre-existing ($(wc -l < $OUT/$t-r2.failed) total)"
  else verdict $OUT d0-$t FAIL "new in r2: $new"; fi
done
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
