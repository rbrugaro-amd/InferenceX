# job2 (node 165, p0): tune the full-chunk bucket at a NON-aligned M (8139, real chunks are 8084-8189) -- the M=8192-tuned CK
# rows are 2.5-3x slower than default at M%256!=0. ck/cktile first, then flydsl.
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work/common.sh; date -u; hostname
docker rm -f infx-g9-tune 2>/dev/null
docker run -d --name infx-g9-tune $GPU --shm-size 64g -v $P:$P -v $S:$S -e PYTHONUNBUFFERED=1 --entrypoint sleep $IMG infinity || exit 1
sleep 3
t=$(date +%s); docker exec -w /app/aiter-test infx-g9-tune python3 $W/prebuild.py module_gemm_a8w8_bpreshuffle_tune module_gemm_a8w8_bpreshuffle_cktile_tune > $W/prebuild_tune2.log 2>&1
echo "prebuild rc=$? $(( $(date +%s)-t ))s"
tune() { # tag untuned libtype
  t=$(date +%s); echo "== $1 start $(date -u +%T)"
  docker exec -w /app/aiter-test infx-g9-tune bash -c "python3 csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py -i $W/$2 -o $W/tuned_$1.csv -o2 $W/profile_$1.csv --libtype $3 -k --mp 8 --batch 8 2>&1" > $W/tune_$1.log 2>&1
  echo "== $1 rc=$? $(( $(date +%s)-t ))s rows $(($(wc -l < $W/tuned_$1.csv)-1))"; grep -a 'Tuning Finished' $W/tune_$1.log
}
tune t1n_ck untuned_t1n.csv ck,cktile
docker exec infx-g9-tune bash -c "chmod a+rw $W/*.csv"
tune t1n_fly untuned_t1n.csv flydsl
docker exec infx-g9-tune bash -c "chmod a+rw $W/*.csv"; date -u
