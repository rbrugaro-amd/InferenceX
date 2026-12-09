docker image inspect sha256:b25115cc3d0ff34dc9d5736e247ef244cabb99e253457da803339b8fa02311d6 --format "{{.Id}} {{.RepoTags}}" || exit 1
# tune.sh (node 040, p0): FlyDSL-only tuning of the 16384 bucket (16K prefill chunks) at M 12000 and 16200; cache on node NVMe.
# (each writes its own tuned/profile CSV -> survives preemption; reruns skip finished buckets). FlyDSL compile cache on node NVMe.
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/v3/work/common.sh; date -u; hostname
while docker ps --format "{{.Names}}" | grep -q "^infx-moe-"; do echo "waiting: infx-moe container running $(date -u +%T)"; sleep 60; done
if [ ! -f $S/flydsl_cache/.seeded ]; then mkdir -p $S/flydsl_cache
  docker run --rm -v $S:$S --entrypoint bash $IMG -c "cp -a $J/flydsl_cache/. $S/flydsl_cache/ && touch $S/flydsl_cache/.seeded"; fi
docker rm -f infx-g9-tune2 2>/dev/null
docker run -d --name infx-g9-tune2 $GPU --shm-size 64g -v $P:$P -v $S:$S -v $S/flydsl_cache:$J/flydsl_cache -e PYTHONUNBUFFERED=1 --entrypoint sleep $IMG infinity || exit 1
sleep 3
for b in ${BUCKETS:-16384}; do
  grep -q 'Tuning Finished' $W/tune_b$b.log 2>/dev/null && { echo "b$b done already"; continue; }
  t=$(date +%s); echo "== b$b start $(date -u +%T)"
  docker exec -w /app/aiter-test infx-g9-tune2 bash -c "python3 csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py -i $W/untuned_b$b.csv -o $W/tuned_b$b.csv -o2 $W/profile_b$b.csv --libtype flydsl -k --mp 8 2>&1; chmod a+rw $W/*.csv" > $W/tune_b$b.log 2>&1
  echo "== b$b rc=$? $(( $(date +%s)-t ))s $(grep -a 'Tuning Finished' $W/tune_b$b.log)"
done
docker rm -f infx-g9-tune2; date -u
bash /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/v3/work/final.sh
