#!/bin/bash
# bench_node.sh: plan item #3 GPU validation, step 1 (one 8-GPU node, ~45 min, all GPUs idle). Runs, in the nightly1204
# image with the aiter overlay src/aiter-qr-rs-ag (aiter#8968 + #8509/#9522 over b1bf2baa8) and the row-tail ATOM tree:
#   1. the GPU unit test tests/distributed/test_tp_row_comm_gpu.py (ca / qr / fly:fp / fly:int8 / fly:int4 through
#      RowComm at the row tail's shapes, numerics graded per path; ATOM_ROW_TAIL_GPU_REQUIRE=ca,qr,fly makes a backend
#      that does not build a failure);
#   2. tools/k3_row_tail_comm_bench.py: NCCL vs each backend at the shapes one prefill step issues (RS [T,7168],
#      AG [T/8,7168], RS [T,3584], RS [T,7168], AG [T/8,7168]), T = 4096 / 8192 / 8197 / 16384, randn and heavy-tailed
#      inputs, per-op us + path + bitwise / rel L2, per-layer and per-step (x92) totals -> bench.json.
# Queue:  runner/q <role> rowtail-bench < notes/tp8dcp8/rowtail_comm/bench_node.sh
# Env: TREE (ATOM tree, default the rowtail worktree), OVL (aiter overlay), BACKENDS, TOKENS.
# Pass: fly:fp (exact) or ca layer time <= 0.75 x NCCL at T=8192 with bitwise RS/AG; for the quantized paths
# (fly:int8, qr) the speed-up is reported with their rel L2 and finally judged by the server A/B GSM8K (ab_arms.sh).
set -o pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
TREE=${TREE:-$W/scratch/atom-k31-tp8-rowtail-comm}
OVL=${OVL:-$AITER_QR_RS_AG}
BACKENDS=${BACKENDS:-"nccl ca qr fly:fp fly:int8 fly:int6 fly:int4"}
TOKENS=${TOKENS:-"4096 8192 8197 16384"}
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_rowtail-comm-bench; mkdir -p $OUT
bash $DRV/prep_node.sh prefill 0 nightly1204 > $OUT/prep.log 2>&1 || { verdict $OUT rowtail-bench FAIL "prep_node"; exit 1; }
bash $DRV/check_overlay_base.sh $IMG_NIGHTLY $OVL > $OUT/overlay_base.log 2>&1 || { verdict $OUT rowtail-bench FAIL "overlay base"; exit 1; }
{ git -C $TREE log -1 --format='atom %H %s'; echo "aiter overlay $(cat $OVL/SOURCE_COMMIT)"; } > $OUT/SOURCES
AITER_EXTRA_MOUNTS=""; source $OVL/mounts.env
docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video --shm-size 64g \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined -v /shared_nfs:/shared_nfs $AITER_EXTRA_MOUNTS \
  -v $TREE/atom:/app/ATOM/atom:ro -v $TREE:/t:ro -v $OUT:/out -e PYTHONDONTWRITEBYTECODE=1 \
  -e AITER_QUICK_REDUCE_QUANTIZATION=INT4 --entrypoint bash $IMG_NIGHTLY -c "
set -x
unset AITER_FLY_RS_AG
# The overlaid quick_reduce_scatter.cu (#8968: 8 ranks, ragged) counts only once its JIT module is rebuilt here.
rm -f /app/aiter-test/aiter/jit/module_quick_reduce_scatter.so
python3 -c 'import aiter.ops.flydsl.quick_rs_ag, aiter.dist.device_communicators.quick_rs_ag, atom.distributed.tp_row_comm as m; print(m.__file__)'
python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest >/dev/null 2>&1
cd /t
ATOM_ROW_TAIL_GPU_REQUIRE=ca,qr,fly timeout 2400 python3 -m pytest -q -s -p no:cacheprovider tests/distributed/test_tp_row_comm_gpu.py 2>&1 | tee /out/gpu_test.log
timeout 3600 torchrun --nproc-per-node 8 tools/k3_row_tail_comm_bench.py --tokens $TOKENS --backends $BACKENDS \
  --dist randn heavy --json /out/bench.json 2>&1 | tee /out/bench.log
cp -v /app/aiter-test/aiter/jit/module_quick_reduce_scatter.so /out/ 2>&1
" > $OUT/run.log 2>&1
echo "docker rc=$?" >> $OUT/run.log
python3 - $OUT/bench.json <<'PY' | tee $OUT/summary.txt
import json, sys
try:
    rows = json.load(open(sys.argv[1]))
except Exception as e:
    sys.exit(f"no bench.json: {e}")
for r in rows:
    if r["tokens"] in (8192, 16384):
        ops = r["ops"]
        exact = all(v["bitwise"] for k, v in ops.items() if k.startswith("ag"))
        err = max(v["rel_l2"] for v in ops.values())
        print(f"T={r['tokens']} {r['dist']:5s} {r['backend']:9s} layer {r['layer_us']:7.1f} us  step {r['step_ms']:6.1f} ms  "
              f"x{(r.get('speedup_vs_nccl') or 0):.2f} vs nccl  ag_exact={exact}  max_rel_l2={err:.2e}  "
              + " ".join(f"{k}:{v['path']}" for k, v in ops.items()))
PY
grep -aE "passed|failed|error" $OUT/gpu_test.log | tail -3 >> $OUT/summary.txt
verdict $OUT rowtail-bench INFO "read summary.txt (pass: exact backend <= 0.75x NCCL layer time at T=8192, AG bitwise)"
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
