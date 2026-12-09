# jobP4 (078, dA): prefill bf16 tuning on GPUs 4-7 once D3 (fp8) is done: (a) 12288x128 at 2 non-aligned M per pow2 bucket 16..16384,
# (b) lm_head 163840x7168 at M 1..15. Prefill image, its own tables only (the prefill mounts no bf16 table).
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-decode/work/common.sh; P4=$PB/work
until grep -q '^D3 rc=' /shared_nfs/rbrugaro/infx_k31_atom/runner/logs/dA-g9d-jobA.log; do sleep 20; done; date -u
docker rm -f infx-g9-fp8 2>/dev/null
[ -f $S/fc_p4/.seeded ] || { mkdir -p $S/fc_p4; docker run --rm -v $S:$S --entrypoint bash $IMG_P -c "cp -a $J/flydsl_cache/. $S/fc_p4/ && touch $S/fc_p4/.seeded"; }
docker rm -f infx-g9-pbf16 2>/dev/null
docker run -d --name infx-g9-pbf16 $GPU --shm-size 64g -v /shared_nfs:/shared_nfs -v $S:$S -v $S/fc_p4:$J/flydsl_cache -e HIP_VISIBLE_DEVICES=4,5,6,7 -e PYTHONUNBUFFERED=1 -e FLYDSL_ALLOW=$W/flydsl_bf16_allow.txt --entrypoint sleep $IMG_P infinity
sleep 3; docker exec infx-g9-pbf16 python3 $W/prune_bf16.py
for s in p4a p4b; do t=$(date +%s)
  docker exec -w /app/aiter-test infx-g9-pbf16 bash -c "python3 csrc/gemm_a16w16/gemm_tuner_pruned.py --input_file $P4/untuned_$s.csv --tuned_file $P4/tuned_$s.csv -o2 $P4/profile_$s.csv --with-hipblaslt --mp 4 --batch 4 2>&1; chmod a+rw $P4/*.csv" > $P4/tune_$s.log 2>&1
  echo "$s rc=$? $(( $(date +%s)-t ))s $(grep -a 'total tuning time' $P4/tune_$s.log)"; done
date -u
