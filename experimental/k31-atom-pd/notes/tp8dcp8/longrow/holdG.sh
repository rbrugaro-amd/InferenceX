W=/shared_nfs/rbrugaro/infx_k31_atom
source $W/driver/spur.env
OV=$W/src/aiter-topk-longrow-ov
source $OV/mounts.env
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_k31-longrow-debug-ties; mkdir -p $OUT
docker run --rm --name $CPREFIX-longrow-dbg --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --shm-size 16g -e HIP_VISIBLE_DEVICES=0 -v /shared_nfs:/shared_nfs $AITER_EXTRA_MOUNTS -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint bash $IMG_NIGHTLY -c "cp $W/src/aiter-topk-longrow/op_tests/test_topk_per_row_long_row_split.py /app/aiter-test/op_tests/;
  for kk in 1024 2048 512; do echo == k=\$kk; DBG_K=\$kk python3 $W/notes/tp8dcp8/longrow/debug_split_ties.py; done" > $OUT/debug.log 2>&1
echo "out $OUT"; grep -v "^\[aiter\]" $OUT/debug.log | tail -60
