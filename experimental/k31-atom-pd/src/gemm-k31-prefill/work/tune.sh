# tune.sh: tuner container infx-g9-tune, prebuild tune modules, then staged tuning (ck/cktile first, FlyDSL after)
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work/common.sh; date -u
docker rm -f infx-g9-tune 2>/dev/null
docker run -d --name infx-g9-tune $GPU --shm-size 64g -v $P:$P -v $S:$S -e PYTHONUNBUFFERED=1 --entrypoint sleep $IMG infinity || exit 1
sleep 3
t=$(date +%s); docker exec -w /app/aiter-test infx-g9-tune python3 $W/prebuild.py module_gemm_a8w8_bpreshuffle_tune module_gemm_a8w8_bpreshuffle_cktile_tune > $W/prebuild_tune.log 2>&1
echo "prebuild rc=$? $(( $(date +%s)-t ))s"
tune() { # tag untuned libtype
  t=$(date +%s); echo "== $1 start $(date -u +%T)"
  docker exec -w /app/aiter-test infx-g9-tune bash -c "python3 csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py -i $W/$2 -o $W/tuned_$1.csv -o2 $W/profile_$1.csv --libtype $3 -k --mp 8 --batch 8 2>&1" > $W/tune_$1.log 2>&1
  echo "== $1 rc=$? $(( $(date +%s)-t ))s rows $(($(wc -l < $W/tuned_$1.csv)-1))"; tail -3 $W/tune_$1.log
}
tune t1_ck untuned_t1.csv ck,cktile
tune t1_fly untuned_t1.csv flydsl
tune t2_ck untuned_t2.csv ck,cktile
tune t3_ck untuned_t3.csv ck,cktile
tune t2_fly untuned_t2.csv flydsl
tune t3_fly untuned_t3.csv flydsl
docker exec infx-g9-tune bash -c "chmod a+rw $W/*.csv $W/*.log" ; date -u
