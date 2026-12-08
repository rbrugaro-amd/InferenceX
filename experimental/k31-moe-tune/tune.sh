#!/bin/bash
# tune.sh: tune aiter's MXFP4 fused-MoE (FlyDSL MXMOE) configs for the Kimi-K3.1-Pro PP8xTP1 prefill shape on one
# 8-GPU MI355X (gfx950) node. Run from this directory; see README.md. Writes everything to ./out/.
set -eo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=$HERE/out; mkdir -p $OUT
IMG=${IMG:-rocm/atom-dev:nightly_202611271632}
AITER_COMMIT=0f8e5c18dcb5c95f5ea9078fa1f47feeff6293b0   # base of the serving image's aiter
AITER_4GIB_FIX=81e98d7a3                                 # ROCm/aiter #8297: MXFP4 MoE weights past 4 GiB per expert
SHAPES=${SHAPES:-untuned_k31_tp1_a4w4_fmoe.csv}          # token buckets 8192, 4096, 16384, 2048 (8192 matters most)
NAME=k31-moe-tune
GPU="--device /dev/kfd --device /dev/dri --group-add video --ipc host --network host --security-opt seccomp=unconfined"
# Same activation / stage-2 settings as the serving prefill: tuning and production must agree.
ENV="-e AITER_SITUV2_A4W4=1 -e AITER_FLYDSL_STAGE2_FP8=1 -e PYTHONUNBUFFERED=1"

docker pull $IMG
docker rm -f $NAME 2>/dev/null || true
docker run -d --name $NAME $GPU --shm-size 64g -v $HERE:/work $ENV --entrypoint sleep $IMG infinity
X="docker exec -w /app/aiter-test $NAME"

# 1) Put aiter on the serving image's commit + the public 4 GiB fix, and record the environment.
$X bash -c "git fetch -q origin $AITER_COMMIT $AITER_4GIB_FIX 2>/dev/null || git fetch -q origin; \
  git checkout -q -f $AITER_COMMIT && git cherry-pick -n $AITER_4GIB_FIX && git log --oneline -1 && git status --short | head -20" \
  > $OUT/aiter_checkout.txt 2>&1
$X bash -c "pip list 2>/dev/null | grep -iE 'flydsl|torch |triton |amd-aiter'; cat /opt/rocm/.info/version; rocm-smi --showproductname | grep -i 'card series' | head -1" \
  > $OUT/env.txt 2>&1
$X grep -c _expert_i32_buffer_tiles aiter/ops/flydsl/kernels/mxfp4_gemm1.py >> $OUT/env.txt
$X python3 csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py --help > $OUT/tune_help.txt 2>&1

# 2) Baseline: what the heuristic fallback (no tuned row) gives today, per bucket.
# A bare --run_config times the -i shapes with the kernels the op picks itself (it ignores -o); no shipped row
# matches this shape, so that is the heuristic fallback. Check out/tune_help.txt if your aiter's CLI differs.
$X bash -c "python3 csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py --mxfp4-flydsl -i /work/val_shapes.csv --run_config 2>&1" \
  > $OUT/baseline_run_config.log 2>&1 || true

# 3) Staged search (default; not --fast-scan, see ROCm/aiter #9427). One bucket at a time so partial results survive.
for tok in $(tail -n +2 $HERE/$SHAPES | cut -d, -f1); do
  (head -1 $HERE/$SHAPES; grep "^$tok," $HERE/$SHAPES) > $OUT/untuned_b$tok.csv
  t=$(date +%s)
  $X bash -c "python3 csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py -i /work/out/untuned_b$tok.csv \
    -o /work/out/tuned_b$tok.csv -o2 /work/out/profile_b$tok.csv --mxfp4-flydsl --mp 8 --errRatio 0.05 2>&1" \
    > $OUT/tune_b$tok.log 2>&1 || echo "bucket $tok tuner rc=$?" >> $OUT/status.txt
  echo "bucket $tok: $(( $(date +%s) - t )) s" >> $OUT/status.txt
done

# 4) Merge the buckets and time the chosen rows with the production op, also at real (non-power-of-two) chunk sizes.
python3 - $OUT <<'PY'
import csv, glob, sys
out = sys.argv[1]; rows, head = [], None
for f in sorted(glob.glob(f"{out}/tuned_b*.csv")):
    with open(f) as fh:
        r = list(csv.reader(fh))
    if len(r) > 1:
        head = head or r[0]; rows += r[1:]
if head:
    with open(f"{out}/kimik31_tp1_a4w4_tuned_fmoe.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(head); w.writerows(rows)
print("merged rows:", len(rows))
PY
# The op reads its table from AITER_CONFIG_FMOE, as serving does; --run_config <csv> would time the bucket sizes only.
[ -f $OUT/kimik31_tp1_a4w4_tuned_fmoe.csv ] && $X bash -c \
  "AITER_CONFIG_FMOE=/work/out/kimik31_tp1_a4w4_tuned_fmoe.csv python3 csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py --mxfp4-flydsl -i /work/val_shapes.csv --run_config 2>&1" \
  > $OUT/tuned_run_config.log 2>&1 || true
docker exec $NAME chmod -R a+rw /work/out || true
docker rm -f $NAME
echo "done: $OUT"
