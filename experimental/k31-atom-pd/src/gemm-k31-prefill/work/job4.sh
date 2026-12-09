# job4: paired re-measure per GPU, back to back: base (image) -> full (CSV 8 rows + rebuilt .so) -> csv-only (7 FlyDSL rows, no .so)
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work/common.sh; date -u
export VMS=4096,4224,4881,5000,6144,6825,7680,8084,8139,8189,8192
i=0; for nk in 49408x7168 12288x7168 7168x12288 7168x6144 4096x1536 18432x1536 67584x7168 7168x33792; do
  ( $RUN --name infx-g9-pb$i -e HIP_VISIBLE_DEVICES=$i -e VAL_MS=$VMS $IMG $W/val.py base $S/out $nk > $W/val2_base_$nk.log 2>&1
    $RUN --name infx-g9-pf$i -e HIP_VISIBLE_DEVICES=$i -e VAL_MS=$VMS $(mounts_fp8 $W/cand_final.csv $W/so_final) $IMG $W/val.py tuned $S/out $nk > $W/val2_full_$nk.log 2>&1
    $RUN --name infx-g9-pc$i -e HIP_VISIBLE_DEVICES=$i -e VAL_MS=$VMS -v $W/cand_fly7.csv:$MC/$F:ro $IMG $W/val.py tuned $S/out $nk > $W/val2_csv_$nk.log 2>&1 ) &
  i=$((i+1)); done
wait; date -u
for t in base full csv; do cat $W/val2_${t}_*.log | grep ^RES | sort -k3,3n -k4,4n -k2,2n > $W/val2_$t.txt; wc -l $W/val2_$t.txt; done
grep -l Traceback $W/val2_*.log; true
