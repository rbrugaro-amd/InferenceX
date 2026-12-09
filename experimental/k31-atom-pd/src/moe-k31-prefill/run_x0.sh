# K3.1 prefill MoE tuning on runner x0 (node 235). Chained; every stage saves to NFS ($W). Re-runnable: skips finished buckets.
set -u
IMG=infx-k31-atom-prefill:main-pp
W=/shared_nfs/rbrugaro/infx_k31_atom/src/moe-k31-prefill; L=$W/logs
MC=/app/aiter-test/aiter/configs/model_configs; FN=kimik31_tp1_a4w4_tuned_fmoe.csv
GPU="--device /dev/kfd --device /dev/dri --group-add video --ipc host --network host --security-opt seccomp=unconfined"
ENV="-e AITER_SITUV2_A4W4=1 -e AITER_FLYDSL_STAGE2_FP8=1 -e PYTHONUNBUFFERED=1"
TUNE=csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py
ts() { date -u +%T; }
echo "[$(ts)] host $(hostname)"
# 0) wait for the G9 job to finish
n=0; while docker ps --format '{{.Names}}' | grep -q '^infx-g9-'; do [ $((n%10)) -eq 0 ] && echo "[$(ts)] waiting for infx-g9-*"; n=$((n+1)); sleep 60; [ $n -gt 360 ] && { echo "g9 still running after 6h"; exit 3; }; done
echo "[$(ts)] no infx-g9-* container; starting"
docker rm -f infx-moe-tune >/dev/null 2>&1
docker run -d --name infx-moe-tune $GPU --shm-size 64g -v $W:$W $ENV --entrypoint sleep $IMG infinity >/dev/null || exit 1
X="docker exec -w /app/aiter-test infx-moe-tune"
# 1) 4 GiB fix check + tuner help + image commit
$X bash -c "grep -c _expert_i32_buffer_tiles aiter/ops/flydsl/kernels/mxfp4_gemm1.py aiter/ops/flydsl/kernels/mxfp4_gemm_common.py; git log --oneline -1 2>/dev/null; ls $MC | grep -i kimik3" > $L/check_4gib.txt 2>&1
echo "[$(ts)] 4GiB check:"; cat $L/check_4gib.txt
$X python3 $TUNE --help > $L/tune_help.txt 2>&1
# 2) baseline (heuristic fallback) at real token counts, production op, same env
val() { # tag extra_docker_args
  docker rm -f infx-moe-val >/dev/null 2>&1
  timeout 2400 docker run --rm --name infx-moe-val $GPU --shm-size 64g -v $W:$W $ENV $2 -w /app/aiter-test --entrypoint bash $IMG \
    -c "python3 $TUNE --mxfp4-flydsl -i $W/val_shapes.csv -o /tmp/none_tuned_fmoe.csv --run_config 2>&1" > $L/val_$1.log 2>&1
  echo "[$(ts)] val_$1 rc=$?"; grep -E "^\s*\(|e2e|OK|error|mismatch|us" $L/val_$1.log | grep -v "^\[aiter\]" | tail -14
}
[ -s $L/val_base.log ] && grep -q "Benchmark" $L/val_base.log || val base ""
# 3) tune bucket by bucket, save after each, validate merged table after each
for t in 8192 4096 16384 2048; do
  if [ -s $W/tuned_b$t.csv ] && [ $(wc -l < $W/tuned_b$t.csv) -ge 2 ]; then echo "[$(ts)] b$t already tuned"; continue; fi
  s=$(date +%s); echo "[$(ts)] tune b$t start"
  timeout 5400 $X bash -c "python3 $TUNE -i $W/untuned_b$t.csv -o $W/tuned_b$t.csv -o2 $W/profile_b$t.csv --mxfp4-flydsl --mp 8 2>&1" > $L/tune_b$t.log 2>&1
  echo "[$(ts)] tune b$t rc=$? $(( $(date +%s)-s ))s"; tail -3 $L/tune_b$t.log; cat $W/tuned_b$t.csv 2>/dev/null | cut -c1-400
  # merge all finished buckets into the candidate table
  $X python3 -c "
import pandas as pd,glob
fs=sorted(glob.glob('$W/tuned_b*.csv')); ds=[pd.read_csv(f) for f in fs if len(open(f).read().splitlines())>1]
pd.concat(ds).to_csv('$W/cand_$FN',index=False) if ds else None
print('merged',fs)"
  [ -s $W/cand_$FN ] && val tuned_after_b$t "-v $W/cand_$FN:$MC/$FN:ro"
done
docker exec infx-moe-tune bash -c "chmod -R a+rw $W" ; docker rm -f infx-moe-tune >/dev/null
echo "[$(ts)] done"
