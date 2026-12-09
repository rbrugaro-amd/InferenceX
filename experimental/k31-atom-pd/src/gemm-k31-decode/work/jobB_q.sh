#
until grep -q "^D2 rc=" /shared_nfs/rbrugaro/infx_k31_atom/runner/logs/dA-g9d-jobA.log && grep -q "^D3 rc=" /shared_nfs/rbrugaro/infx_k31_atom/runner/logs/dA-g9d-jobA.log; do sleep 20; done
docker rm -f infx-g9-bf16
# jobB (after D2 tuning): D2/D3 candidates (minus keys in image + GEMM_MOUNTS tables) -> paired base/tuned validation -> exact-M prune -> deliverables
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-decode/work/common.sh; date -u
PYD="docker run --rm --name infx-g9-py $GPU -v /shared_nfs:/shared_nfs $GEMM_MOUNTS -w /app/aiter-test --entrypoint python3 $IMG_D"
$PYD $W/sel_new.py bf16 $W/tuned_d2_bf16.csv $W/cand_bf16.csv > $W/sel_bf16.txt 2>&1; tail -25 $W/sel_bf16.txt
$PYD $W/sel_new.py fp8 $W/tuned_d3_fp8.csv $W/cand_fp8.csv > $W/sel_fp8.txt 2>&1; tail -9 $W/sel_fp8.txt
TM="-v $W/cand_bf16.csv:$MC/$FB:ro -v $W/cand_fp8.csv:$MC/$F8:ro"
# GPUs 0-3 only (4-7 run the P4 tuner): one sequential base->tuned list per GPU
vb() { # gpu nk idx
  f=$W/shapes_$(echo $2 | tr , x).csv; { echo M,N,K; awk -F, -v nk="$2" 'NR>1 && $2","$3==nk{print $1","$2","$3}' $W/untuned_d2_bf16.csv; } > $f
  $RUN --name infx-g9-vb$3 -e HIP_VISIBLE_DEVICES=$1 $GEMM_MOUNTS $IMG_D $W/val_bf16.py base $S/out $f > $W/valB_base_$3.log 2>&1
  $RUN --name infx-g9-vt$3 -e HIP_VISIBLE_DEVICES=$1 $GEMM_MOUNTS $TM $IMG_D $W/val_bf16.py tuned $S/out $f > $W/valB_tuned_$3.log 2>&1; }
v8() { $RUN --name infx-g9-vb8 -e HIP_VISIBLE_DEVICES=$1 -e VAL_MS=5,10,20,40,80,128 $GEMM_MOUNTS $IMG_D $G9/val.py base $S/out8 4096x1536 > $W/val8_base.log 2>&1
  $RUN --name infx-g9-vt8 -e HIP_VISIBLE_DEVICES=$1 -e VAL_MS=5,10,20,40,80,128 $GEMM_MOUNTS $TM $IMG_D $G9/val.py tuned $S/out8 4096x1536 > $W/val8_tuned.log 2>&1; }
( vb 0 28672,7168 0 ) & ( vb 1 7168,14336 1 ) & ( vb 2 7168,6144 2; v8 2 ) & ( vb 3 8192,7168 3; vb 3 12288,128 4 ) &
wait; date -u
cat $W/valB_base_*.log | grep ^RES > $W/valB_base.txt; cat $W/valB_tuned_*.log | grep ^RES > $W/valB_tuned.txt
grep ^RES $W/val8_base.log > $W/val8_base.txt; grep ^RES $W/val8_tuned.log > $W/val8_tuned.txt; wc -l $W/val*_base.txt $W/val*_tuned.txt
grep -l Traceback $W/val*.log
PY0="docker run --rm --name infx-g9-py -v /shared_nfs:/shared_nfs --entrypoint python3 $IMG_D"
$PY0 $W/prune_exact.py $W/cand_bf16.csv $W/valB_base.txt $W/valB_tuned.txt $D/$FB > $W/prune_bf16.txt 2>&1; cat $W/prune_bf16.txt
$PY0 $W/prune_exact.py $W/cand_fp8.csv $W/val8_base.txt $W/val8_tuned.txt $D/$F8 > $W/prune_fp8.txt 2>&1; cat $W/prune_fp8.txt
docker run --rm -v /shared_nfs:/shared_nfs --entrypoint bash $IMG_D -c "chmod a+rw $D/*.csv $W/*.csv 2>/dev/null"; date -u
