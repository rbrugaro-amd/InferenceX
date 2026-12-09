# P7 (078, dA): standalone repro on GPU 0 || tune-module prebuild (CPU), then ck/cktile candidates at M 16200/16300 (errRatio per kernel)
IMG=sha256:b25115cc3d0ff34dc9d5736e247ef244cabb99e253457da803339b8fa02311d6; P7=/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/p7
GPU="--device /dev/kfd --device /dev/dri --group-add video --ipc host --network host --security-opt seccomp=unconfined"
date -u; docker ps --format '{{.Names}}'
docker run --rm --name infx-g9-p7r $GPU -v /shared_nfs:/shared_nfs -e HIP_VISIBLE_DEVICES=0 -w /app/aiter-test --entrypoint python3 $IMG $P7/repro.py 15800,15887,15888,16000,16200,16300,16384 > $P7/repro.log 2>&1 &
docker rm -f infx-g9-p7t 2>/dev/null
docker run -d --name infx-g9-p7t $GPU --shm-size 64g -v /shared_nfs:/shared_nfs -e PYTHONUNBUFFERED=1 -e HIP_VISIBLE_DEVICES=1,2,3,4,5,6,7 --entrypoint sleep $IMG infinity
docker exec -w /app/aiter-test infx-g9-p7t python3 /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work/prebuild.py module_gemm_a8w8_bpreshuffle_tune module_gemm_a8w8_bpreshuffle_cktile_tune > $P7/prebuild.log 2>&1; echo "prebuild rc=$? $(date -u +%T)"
wait; echo "repro done $(date -u +%T)"
t=$(date +%s); docker exec -w /app/aiter-test infx-g9-p7t bash -c "python3 csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py -i $P7/untuned_p7.csv -o $P7/tuned_p7.csv -o2 $P7/profile_p7.csv --libtype ck,cktile --mp 7 2>&1; chmod a+rw $P7/*.csv" > $P7/tune.log 2>&1
echo "tune rc=$? $(( $(date +%s)-t ))s $(grep -a 'total tuning time' $P7/tune.log)"
docker rm -f infx-g9-p7t; docker ps -a --format '{{.Names}}' | grep infx-g9 || echo "no infx-g9 containers"; date -u
