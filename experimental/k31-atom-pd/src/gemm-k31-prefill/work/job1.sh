# job1 (node 165, runner p0): candidate from t1_ck -> rebuild .so (CPU) || base microbench (8 GPUs) -> tuned microbench
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work/common.sh; date -u; hostname
docker ps --format '{{.Names}}'; df -h $S | tail -1
export VMS=4096,4224,4881,5000,6144,6825,7680,8084,8139,8189,8192
docker run --rm -v $P:$P --entrypoint python3 $IMG $W/merge.py $W/cand_ck.csv $W/tuned_t1_ck.csv > $W/merge_ck.txt 2>&1; tail -2 $W/merge_ck.txt
bash $W/build_so.sh $W/cand_ck.csv $W/so_ck > $W/build_so_ck.log 2>&1 &
BP=$!
i=0; for nk in 49408x7168 12288x7168 7168x12288 7168x6144 4096x1536 18432x1536 67584x7168 7168x33792; do
  $RUN --name infx-g9-vb$i -e HIP_VISIBLE_DEVICES=$i -e VAL_MS=$VMS $IMG $W/val.py base $S/out $nk > $W/val_base_$nk.log 2>&1 &
  i=$((i+1)); done
wait; date -u; tail -3 $W/build_so_ck.log
cat $W/val_base_*.log | grep ^RES | sort -k3,3n -k4,4n -k2,2n > $W/val_base_ck.txt; wc -l $W/val_base_ck.txt
i=0; for nk in 49408x7168 12288x7168 7168x12288 7168x6144 4096x1536 18432x1536 67584x7168 7168x33792; do
  $RUN --name infx-g9-vt$i -e HIP_VISIBLE_DEVICES=$i -e VAL_MS=$VMS $(mounts_fp8 $W/cand_ck.csv $W/so_ck) $IMG $W/val.py tuned $S/out $nk > $W/val_tuned_ck_$nk.log 2>&1 &
  i=$((i+1)); done
wait; date -u
cat $W/val_tuned_ck_*.log | grep ^RES | sort -k3,3n -k4,4n -k2,2n > $W/val_tuned_ck.txt; wc -l $W/val_tuned_ck.txt
grep -l Traceback $W/val_*.log
