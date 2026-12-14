#!/bin/bash
# unit_tests.sh: prefill r6-4372 (infx/k31-tp8dcp8-prefill-r6-4372 = r5 + ROCm/ATOM #4372 port: ANCHOR_TIER_CHUNK through
# multi, RETAIN_WAITING_PREFIX, DROP_SUPERSEDED_CKPT; all default off) CPU unit tests.
# CPU only, no GPU, no node: runs on the login node with the CPU-torch venv /shared_nfs/rbrugaro/venvs/atomcpu (~2-4 min,
# nice'd, TMPDIR on NFS since /tmp is full). Same lists on r6 and on the base r5 tree (files that exist there), so a base
# failure reads as pre-existing, as prefill_r3/prefill_r5 unit_tests.sh did.
#   bash notes/tp8dcp8/prefill_r6/unit_tests.sh
# Results: runs/<UTC>_prefill-r6-unit/. Pass: the three new files pass and no new failure vs base.
set -o pipefail
W=/shared_nfs/rbrugaro/infx_k31_atom
TREE=${TREE:-$W/src/atom-k31-tp8-prefill-r6-4372}
BASE=${BASE:-$W/src/atom-k31-tp8-prefill-r5}
PY=${PY:-/shared_nfs/rbrugaro/venvs/atomcpu/bin/python}
OUT=${OUT:-$W/runs/$(date -u +%Y%m%dT%H%MZ)_prefill-r6-unit}; mkdir -p $OUT/tmp
export TMPDIR=$OUT/tmp PYTHONDONTWRITEBYTECODE=1
{ git -C $TREE log -1 --format='atom %H %s'; git -C $BASE log -1 --format='base %H %s'; $PY -c 'import sys,torch;print("python",sys.version.split()[0],"torch",torch.__version__)'; } > $OUT/SOURCES
NEW_TESTS="tests/test_anchor_tier_chunk.py tests/test_queue_retention.py tests/test_superseded_checkpoints.py"
OLD_TESTS="tests/test_block_pool.py tests/test_block_manager.py tests/test_page_unit_checkpoint.py
  tests/test_page_unit_checkpoint_leases.py tests/test_state_checkpoint.py tests/test_kda_midstep_checkpoints.py
  tests/test_state_offload_index.py tests/test_state_offload_supersede.py tests/test_scheduler.py
  tests/test_prefill_scheduler.py tests/test_scheduler_waiting_order.py tests/test_prefill_delayer.py
  tests/test_multi_connector.py tests/test_kv_connector_scheduler.py tests/test_lmcache_offload_connector.py
  tests/test_offload_shell.py tests/test_envs.py"
existing() { local f out=""; for f in $2; do [ -e $1/$f ] && out="$out $f"; done; echo $out; }
run() {  # run <tree> <name> <tests>
  ( cd $1 && timeout 1800 nice -n 10 $PY -m pytest -q -p no:cacheprovider -rfE $3 ) > $OUT/$2.log 2>&1
  echo "$2 rc=$?" >> $OUT/summary.txt
  grep -aE "^(FAILED|ERROR) " $OUT/$2.log | sed 's/ - .*//' | sort -u > $OUT/$2.failed
  tail -1 $OUT/$2.log >> $OUT/summary.txt
}
run $TREE new-r6 "$NEW_TESTS"
run $TREE old-r6 "$(existing $TREE "$OLD_TESTS")"
run $BASE old-base "$(existing $BASE "$OLD_TESTS")"
new=$(comm -23 $OUT/old-r6.failed $OUT/old-base.failed | tr '\n' ' ')
{
  if grep -q "^new-r6 rc=0" $OUT/summary.txt; then echo "r6-new PASS $(sed -n 2p $OUT/summary.txt)"; else echo "r6-new FAIL $(sed -n 2p $OUT/summary.txt)"; fi
  if [ -z "$new" ]; then echo "r6-old PASS no new failure vs r5 ($(wc -l < $OUT/old-r6.failed) pre-existing)"; else echo "r6-old FAIL new: $new"; fi
} | tee $OUT/VERDICT
rm -rf $OUT/tmp
