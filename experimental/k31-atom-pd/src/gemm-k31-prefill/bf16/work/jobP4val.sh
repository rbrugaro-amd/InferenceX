# jobP4val: select (regret per bucket) -> paired base/tuned on the prefill image (all 8 GPUs) -> bucket prune -> deliverable
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-decode/work/common.sh; P4=$PB/work; date -u
until grep -q '^p4b rc=' /shared_nfs/rbrugaro/infx_k31_atom/runner/logs/dA-g9d-p4.log && grep -q '^EXIT' /shared_nfs/rbrugaro/infx_k31_atom/runner/logs/dA-g9d-jobB.log; do sleep 20; done
docker rm -f infx-g9-pbf16 2>/dev/null
PYP="docker run --rm --name infx-g9-py $GPU -v /shared_nfs:/shared_nfs -w /app/aiter-test --entrypoint python3 $IMG_P"
$PYP $P4/select_bf16.py $P4/cand_p4.csv $(ls $P4/profile_p4a.csv $P4/profile_p4b.csv 2>/dev/null) > $P4/select.txt 2>&1; cat $P4/select.txt | tail -25
MA=9,12,16,18,25,32,35,49,64,74,100,128,140,190,256,270,380,512,563,702,1024,1114,1536,2048,2304,3244,4096,4881,6825,8084,8189,8192,9500,13777,16300
TM="-v $P4/cand_p4.csv:$MC/$FPB:ro"
vp() { # gpu tag M-list N K
  f=$P4/shapes_$2.csv; { echo M,N,K; for m in $(echo $3 | tr , ' '); do echo $m,$4,$5; done; } > $f
  $RUN --name infx-g9-pb$1 -e HIP_VISIBLE_DEVICES=$1 $IMG_P $W/val_bf16.py base $S/outp $f > $P4/val_base_$2.log 2>&1
  $RUN --name infx-g9-pt$1 -e HIP_VISIBLE_DEVICES=$1 $TM $IMG_P $W/val_bf16.py tuned $S/outp $f > $P4/val_tuned_$2.log 2>&1; }
A1=$(echo $MA | cut -d, -f1-18); A2=$(echo $MA | cut -d, -f19-)
( vp 0 a1 $A1 12288 128 ) & ( vp 1 a2 $A2 12288 128 ) & ( vp 2 b1 1,2,3,4,5 163840 7168 ) & ( vp 3 b2 6,7,8,9,10 163840 7168 ) & ( vp 4 b3 11,12,13,14,15,16 163840 7168 ) &
wait; date -u
cat $P4/val_base_*.log | grep ^RES > $P4/val_base.txt; cat $P4/val_tuned_*.log | grep ^RES > $P4/val_tuned.txt; wc -l $P4/val_base.txt $P4/val_tuned.txt; grep -l Traceback $P4/val_*.log
docker run --rm --name infx-g9-py -v /shared_nfs:/shared_nfs --entrypoint python3 $IMG_P $P4/prune_bucket.py $P4/cand_p4.csv $P4/val_base.txt $P4/val_tuned.txt $PB/$FPB > $P4/prune.txt 2>&1; cat $P4/prune.txt
docker run --rm -v /shared_nfs:/shared_nfs --entrypoint bash $IMG_P -c "chmod a+rw $PB/*.csv $P4/*.csv 2>/dev/null"
docker ps -a --format '{{.Names}}' | grep infx-g9 || echo "no infx-g9 containers"; date -u
