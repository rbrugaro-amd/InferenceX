# val.sh CAND.csv TAG: paired per GPU: base (image) then tuned (CAND mounted as the kimik31prefill CSV) for 7 shapes x VMS
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/v3/work/common.sh; date -u
CAND=$1; TAG=$2
export VMS=${VMS:-9,10,12,15,16,18,20,25,28,31,32,35,39,49,57,61,64,74,84,100,115,122,128,140,158,190,223,241,256,270,302,380,400,439,467,470,512,563,607,702,825,979,1024,1114,1217,1536,1789,1986,2048,2304,2786,3244,3663,3963,4096,8139}
i=0; for nk in 49408x7168 12288x7168 7168x12288 7168x6144 4096x1536 18432x1536 67584x7168; do
  ( $RUN --name infx-g9-b$i -e HIP_VISIBLE_DEVICES=$i -e VAL_MS=$VMS $IMG $W1/val.py base $S/out $nk > $W/val_${TAG}_base_$nk.log 2>&1
    $RUN --name infx-g9-t$i -e HIP_VISIBLE_DEVICES=$i -e VAL_MS=$VMS -v $CAND:$MC/$F:ro $IMG $W1/val.py tuned $S/out $nk > $W/val_${TAG}_tuned_$nk.log 2>&1 ) &
  i=$((i+1)); done
wait; date -u
for t in base tuned; do cat $W/val_${TAG}_${t}_*.log | grep ^RES | sort -k3,3n -k4,4n -k2,2n > $W/val_${TAG}_$t.txt; wc -l $W/val_${TAG}_$t.txt; done
grep -l Traceback $W/val_${TAG}_*.log; true
