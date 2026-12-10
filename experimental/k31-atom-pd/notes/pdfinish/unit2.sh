#!/bin/bash
# unit2.sh: CPU tests for the pd-finish branch against its base (cf934a683): every tests/ file that mentions a producer,
# defers_output, a deferred status queue or state transfer slots, plus the ported/new files. Reports failures per tree
# so pre-existing ones are told apart. black/ruff on the files the branch changed.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
NEW=$W/src/atom-k31-tp8-pd-finish; BASE=$W/src/atom-k31-tp8-rowtail-comm
F=$(cd $NEW && { grep -lE "producer|defers_output|deferred_status|state_transfer_slots|is_deferred_out|_inflight_token_block|pp_inflight" tests/*.py; \
  echo tests/test_step_profile.py tests/test_pd_producer_defer_output.py tests/test_attn_family.py tests/test_output_transfer_runner.py tests/test_envs.py; } \
  | tr ' ' '\n' | sort -u | grep -vE "gpu_e2e|_gpu\.py" | tr '\n' ' ')
echo "files: $(echo $F | wc -w)"
run() {  # run <tree> <label>
  docker run --rm --network host --ipc host --shm-size 8g -e HIP_VISIBLE_DEVICES= \
    -v /shared_nfs:/shared_nfs -v $1/atom:/app/ATOM/atom:ro -v $1:/t:ro -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint bash $IMG_NIGHTLY -c "python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest >/dev/null 2>&1
      cd /t && for f in $F; do [ -f \$f ] && echo \$f; done > /tmp/files; timeout 2400 python3 -m pytest -q -p no:cacheprovider -rfE \$(cat /tmp/files) 2>&1 | grep -E '^(FAILED|ERROR)|passed|failed' | sed 's/ - .*//' "
}
echo "=== NEW $(git -C $NEW log --oneline -1)"; run $NEW new | tee /tmp/pdf_new.txt
echo "=== BASE $(git -C $BASE log --oneline -1)"; run $BASE base | tee /tmp/pdf_base.txt
echo "=== failing only on NEW:"; comm -23 <(grep -E '^(FAILED|ERROR)' /tmp/pdf_new.txt | sort) <(grep -E '^(FAILED|ERROR)' /tmp/pdf_base.txt | sort)
L=$(cd $NEW && git diff --name-only cf934a683 HEAD -- '*.py' | tr '\n' ' ')
docker run --rm -v $NEW:/t:ro --entrypoint bash $IMG_NIGHTLY -c "pip install -q black ruff >/dev/null 2>&1; cd /t && black --check $L 2>&1 | tail -3; RUFF_CACHE_DIR=/tmp/rc ruff check $L 2>&1 | tail -4"
