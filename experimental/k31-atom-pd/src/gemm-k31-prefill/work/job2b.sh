# job2b: stop the t1n_fly run (7168x33792 FlyDSL compiles crawl, GPUs idle), retune FlyDSL for the other 7 shapes
# reusing the container's FlyDSL compile cache; then job3.
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work/common.sh; date -u
docker exec infx-g9-tune bash -c 'pgrep -a python3 | cut -c1-120 | head -3; kill $(pgrep python3); sleep 10; kill -9 $(pgrep python3) 2>/dev/null; pgrep -c python3'
sleep 20
t=$(date +%s)
docker exec -w /app/aiter-test infx-g9-tune bash -c "python3 csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py -i $W/untuned_t1n_no33792.csv -o $W/tuned_t1n_fly.csv -o2 $W/profile_t1n_fly.csv --libtype flydsl -k --mp 8 --batch 8 2>&1" > $W/tune_t1n_fly7.log 2>&1
echo "fly7 rc=$? $(( $(date +%s)-t ))s"; grep -a 'Tuning Finished' $W/tune_t1n_fly7.log
docker exec infx-g9-tune bash -c "chmod a+rw $W/*.csv"
bash $W/job3.sh
