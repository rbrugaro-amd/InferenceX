# jobA (node 078, dA): wait for the C=128 benchmark to end, probe, then tune D2 (bf16, GPUs 0-3) || D3 (fp8, GPUs 4-7)
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-decode/work/common.sh; hostname
A=/shared_nfs/rbrugaro/infx_k31_atom/runs/20261209T0043Z_k31-fullstack-c128-1h/arm.log
until grep -q "client exit" $A && ! docker ps --format '{{.Names}}' | grep -qE '^infx-(decode|prefill)'; do sleep 30; done
date -u; docker ps --format '{{.Names}}'; docker images --format '{{.ID}} {{.Repository}}:{{.Tag}}' | grep -E 'b9badaf5fb78|b25115cc3d0f'
rocm-smi --showmeminfo vram | awk '/Used/{s+=$NF} END{printf "vram used %d GiB\n", s/2^30}'
docker run --rm --name infx-g9-probe -v $W:$W --entrypoint bash $IMG_D -c "cp /app/aiter-test/aiter/tuned_gemm.py $W/tuned_gemm_decode.py; ls /app/aiter-test/csrc/gemm_a16w16/ | head -30; python3 /app/aiter-test/csrc/gemm_a16w16/gemm_tuner.py --help 2>&1 | grep -E 'libtype|with-hipblaslt|input_file|tuned_file|batch' | head"
for t in bf16 fp8; do [ -f $S/fc_$t/.seeded ] || { mkdir -p $S/fc_$t; docker run --rm -v $S:$S --entrypoint bash $IMG_D -c "cp -a $J/flydsl_cache/. $S/fc_$t/ && touch $S/fc_$t/.seeded"; }; done
docker rm -f infx-g9-bf16 infx-g9-fp8 2>/dev/null
docker run -d --name infx-g9-bf16 $GPU --shm-size 64g -v /shared_nfs:/shared_nfs -v $S:$S $GEMM_MOUNTS -v $S/fc_bf16:$J/flydsl_cache -e HIP_VISIBLE_DEVICES=0,1,2,3 -e PYTHONUNBUFFERED=1 -e FLYDSL_ALLOW=$W/flydsl_bf16_allow.txt --entrypoint sleep $IMG_D infinity
docker run -d --name infx-g9-fp8 $GPU --shm-size 64g -v /shared_nfs:/shared_nfs -v $S:$S $GEMM_MOUNTS -v $S/fc_fp8:$J/flydsl_cache -e HIP_VISIBLE_DEVICES=4,5,6,7 -e PYTHONUNBUFFERED=1 --entrypoint sleep $IMG_D infinity
sleep 3; docker exec infx-g9-bf16 python3 $W/prune_bf16.py
( t=$(date +%s); docker exec -w /app/aiter-test infx-g9-bf16 bash -c "python3 csrc/gemm_a16w16/gemm_tuner_pruned.py --input_file $W/untuned_d2_bf16.csv --tuned_file $W/tuned_d2_bf16.csv -o2 $W/profile_d2_bf16.csv --with-hipblaslt --mp 4 --batch 4 2>&1; chmod a+rw $W/*.csv" > $W/tune_d2_bf16.log 2>&1
  echo "D2 rc=$? $(( $(date +%s)-t ))s $(grep -a 'total tuning time' $W/tune_d2_bf16.log)" ) &
( t=$(date +%s); docker exec -w /app/aiter-test infx-g9-fp8 bash -c "python3 csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py -i $W/untuned_d3_fp8.csv -o $W/tuned_d3_fp8.csv -o2 $W/profile_d3_fp8.csv --libtype flydsl -k --mp 4 2>&1; chmod a+rw $W/*.csv" > $W/tune_d3_fp8.log 2>&1
  echo "D3 rc=$? $(( $(date +%s)-t ))s $(grep -a 'total tuning time' $W/tune_d3_fp8.log)" ) &
wait; date -u
