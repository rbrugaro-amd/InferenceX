# job3 (node 165, p0): final candidate = best of t1n ck/cktile/flydsl at M=8139, stored as M=8192 -> rebuild .so -> tuned microbench
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work/common.sh; date -u; hostname
export VMS=4096,4224,4881,5000,6144,6825,7680,8084,8139,8189,8192
docker run --rm -v $P:$P -e RELABEL=8139:8192 --entrypoint python3 $IMG $W/merge.py $W/cand_final.csv $W/tuned_t1n_ck.csv $W/tuned_t1n_fly.csv > $W/merge_final.txt 2>&1; cat $W/merge_final.txt
bash $W/build_so.sh $W/cand_final.csv $W/so_final > $W/build_so_final.log 2>&1; echo "build rc=$?"; tail -3 $W/build_so_final.log
i=0; for nk in 49408x7168 12288x7168 7168x12288 7168x6144 4096x1536 18432x1536 67584x7168 7168x33792; do
  $RUN --name infx-g9-vf$i -e HIP_VISIBLE_DEVICES=$i -e VAL_MS=$VMS $(mounts_fp8 $W/cand_final.csv $W/so_final) $IMG $W/val.py tuned $S/out $nk > $W/val_tuned_final_$nk.log 2>&1 &
  i=$((i+1)); done
wait; date -u
cat $W/val_tuned_final_*.log | grep ^RES | sort -k3,3n -k4,4n -k2,2n > $W/val_tuned_final.txt; wc -l $W/val_tuned_final.txt
grep -l Traceback $W/val_tuned_final_*.log; true
