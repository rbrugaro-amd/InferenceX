# The image's test_topk_per_row.py decode sections with the flag on, every regression but flydsl-decode-gates (which
# asserts the stock band that the flag deliberately re-routes).
W=/shared_nfs/rbrugaro/infx_k31_atom
source $W/driver/spur.env
OV=$W/src/aiter-topk-longrow-ov
for i in $(seq 30); do u=$(timeout 60 rocm-smi --showmeminfo vram | awk '/Used/{s+=$NF} END{printf "%d", s/2^30}'); [ "$u" -le 16 ] && break; sleep 10; done
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_k31-longrow-unit-stock-flag1; mkdir -p $OUT
source $OV/mounts.env
docker run --rm --name $CPREFIX-longrow-stock1 --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --shm-size 16g -e HIP_VISIBLE_DEVICES=0 -e AITER_TOPK_DECODE_LONG_ROW_SPLIT=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -v /shared_nfs:/shared_nfs $AITER_EXTRA_MOUNTS --entrypoint bash $IMG_NIGHTLY -c "cd /app/aiter-test &&
    timeout 2400 python3 op_tests/test_topk_per_row.py --sections regressions decode --regressions mb-workspace-reuse flydsl-decode-split-reuse flydsl-decode-stable-launch-forms flydsl-one-block-long-rows -c 8 4096 32768 90000 131072 200000 -b 4 16 24 -n 1 4 -k 512 2048; echo topk_per_row-rc=\$?" > $OUT/flag1.log 2>&1
grep -h "rc=" $OUT/*.log
for i in $(seq 30); do u=$(timeout 60 rocm-smi --showmeminfo vram | awk '/Used/{s+=$NF} END{printf "%d", s/2^30}'); [ "$u" -le 16 ] && break; sleep 10; done
F=AITER_TOPK_DECODE_LONG_ROW_SPLIT=1
bash $W/notes/tp8dcp8/longrow/kbench_job.sh final-mix $OV "default default@$F" 60 80 120 --scen s16,mix64k_16k,mix94k_16k,mix112k_16k,mix128k_16k
# ruff on the changed files, and on the image's versions of the same files (stdin, the repo's config), to separate
# pre-existing findings from new ones
docker run --rm --network host -v /shared_nfs:/shared_nfs --entrypoint bash $IMG_NIGHTLY -c "pip install -q ruff >/dev/null 2>&1; cd $W/src/aiter-topk-longrow
  for f in aiter/ops/topk_decode_gate.py aiter/ops/flydsl/kernels/topk/topk_per_row_decode.py aiter/ops/flydsl/topk/topk_per_row.py aiter/ops/topk.py op_tests/test_topk_per_row_long_row_split.py; do
    echo \"== new \$f\"; python3 -m ruff check --no-cache --output-format concise \$f 2>&1 | tail -6
    git -c safe.directory='*' cat-file -e b1bf2baa8:\$f 2>/dev/null && { echo \"== base \$f\"; git -c safe.directory='*' show b1bf2baa8:\$f | python3 -m ruff check --no-cache --output-format concise --stdin-filename \$f - 2>&1 | tail -6; }
  done" > $OUT/ruff.log 2>&1
cat $OUT/ruff.log
