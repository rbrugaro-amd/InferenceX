# The image's own top-k tests (scripts) with the committed overlay, flag off and on; then the real-plane final bench.
W=/shared_nfs/rbrugaro/infx_k31_atom
source $W/driver/spur.env
OV=$W/src/aiter-topk-longrow-ov
waitidle() { for i in $(seq 30); do u=$(timeout 60 rocm-smi --showmeminfo vram | awk '/Used/{s+=$NF} END{printf "%d", s/2^30}'); [ "$u" -le 16 ] && return; sleep 10; done; }
waitidle
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_k31-longrow-unit-stock-scripts; mkdir -p $OUT
source $OV/mounts.env
g=0
for flag in 0 1; do
  docker run --rm --name $CPREFIX-longrow-stock$flag --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
    --shm-size 16g -e HIP_VISIBLE_DEVICES=$g -e AITER_TOPK_DECODE_LONG_ROW_SPLIT=$flag -e PYTHONDONTWRITEBYTECODE=1 \
    -v /shared_nfs:/shared_nfs $AITER_EXTRA_MOUNTS --entrypoint bash $IMG_NIGHTLY -c "cd /app/aiter-test &&
      timeout 2400 python3 op_tests/test_topk_per_row.py --sections regressions decode -c 8 4096 32768 90000 131072 200000 -b 4 16 24 -n 1 4 -k 512 2048 > /dev/stdout 2>&1; echo topk_per_row-rc=\$?
      timeout 1800 python3 op_tests/test_topk_per_row_stable.py 2>&1 | tail -40; echo stable-rc=\${PIPESTATUS[0]}" > $OUT/flag$flag.log 2>&1 &
  g=$((g + 1))
done
wait
grep -h "rc=" $OUT/*.log
waitidle
F=AITER_TOPK_DECODE_LONG_ROW_SPLIT=1
D=$W/runs/20261211T0036Z_k31-longrow-r1-off/decode0
KB_DIST=file:$D/topk_dump.rank0.pt,$D/topk_dump.rank1.pt bash $W/notes/tp8dcp8/longrow/kbench_job.sh final-real $OV "default default@$F default@KB_PREP=flush default@$F+KB_PREP=flush" 60 80 85 120 --scen real,realshort
