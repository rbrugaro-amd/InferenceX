#!/bin/bash
# D1 (plan section 2 D, item #3): aiter QR reduce-scatter (#8968) and Lamport RS/AG (#9522) against RCCL at TP8 on one node,
# from the overlay src/aiter-qr-rs-ag over the nightly1204 image's aiter (b1bf2baa8). No ATOM involved.
# Queue: runner/q <role> d1-coll < notes/tp8dcp8/validate/d1_collectives.sh      (~1.25 h, 1 node, all 8 GPUs idle)
# Shapes: the K3 row tail at 8K chunks is RS/AG of [8192, 7168] bf16 (117 MB); also 4096 and 16384 rows, and [8192, 4480]
# (the latent width plan item #8 would gather). Results: runs/<UTC>_d1-collectives/.
# Pass (plan): >= 1.8x vs RCCL for RS and AG at 8192 x 7168, bf16-exact. Note #8968's qr_reduce_scatter is the INT4
# QuickReduce codec (bounded error, not exact); the bf16-exact candidate is #9522's level FP (SQNR "exact").
set -o pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_d1-collectives; mkdir -p $OUT
OVL=${OVL:-$AITER_QR_RS_AG}
bash $DRV/prep_node.sh prefill 0 nightly1204 > $OUT/prep.log 2>&1 || { verdict $OUT d1 FAIL "prep_node (see prep.log)"; exit 1; }
bash $DRV/check_overlay_base.sh $IMG_NIGHTLY $OVL > $OUT/overlay_base.log 2>&1 || { verdict $OUT d1 FAIL "overlay base mismatch (see overlay_base.log)"; exit 1; }
cat $OVL/SOURCE_COMMIT > $OUT/SOURCES
AITER_EXTRA_MOUNTS=""; source $OVL/mounts.env
docker run --rm --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video --shm-size 64g \
  --cap-add SYS_PTRACE --security-opt seccomp=unconfined -v /shared_nfs:/shared_nfs $AITER_EXTRA_MOUNTS \
  --entrypoint bash $IMG_NIGHTLY -c "
set -x
# The overlaid csrc/kernels/quick_reduce_scatter.cu only counts once its JIT module is rebuilt (container-local).
rm -f /app/aiter-test/aiter/jit/module_quick_reduce_scatter.so
mkdir -p /app/aiter-test/op_tests/multigpu_tests /app/aiter-test/op_tests/flydsl_tests
cp $OVL/op_tests/multigpu_tests/*.py /app/aiter-test/op_tests/multigpu_tests/
cp $OVL/op_tests/flydsl_tests/*.py /app/aiter-test/op_tests/flydsl_tests/
cd /app/aiter-test
python3 -c 'import aiter, aiter.ops.flydsl.quick_rs_ag, aiter.dist.device_communicators.quick_rs_ag; print(aiter.__file__)'
timeout 1800 python3 op_tests/multigpu_tests/test_quick_reduce_scatter.py -w 8 -d bf16 -n 7168 -t 4096 8192 16384 2>&1 | tee /tmp/qr_rs.log
timeout 2400 python3 op_tests/multigpu_tests/bench_flydsl_quick_rs_ag.py --tp 8 --operation rs ag rs_ag --level FP INT8 INT4 RAW \
  -s 4096,7168 8192,7168 16384,7168 8192,4480 2>&1 | tee /tmp/rs_ag.log
timeout 1200 python3 -m pytest -q -p no:cacheprovider op_tests/multigpu_tests/test_flydsl_quick_rs_ag.py -x 2>&1 | tail -20
# Keep the rebuilt #8968 module: mounting it next to the overlay lets a server use qr_reduce_scatter without a rebuild.
cp -v /app/aiter-test/aiter/jit/module_quick_reduce_scatter.so $OUT/ 2>&1
" > $OUT/d1.log 2>&1
echo "docker rc=$?" >> $OUT/d1.log
python3 - $OUT/d1.log <<'PY' | tee $OUT/summary.txt
import re, sys
rows, hdr = [], None
for line in open(sys.argv[1], errors="replace"):
    line = line.strip()
    if not line.startswith("|"):
        hdr = None
        continue
    cells = [c.strip() for c in line.strip("|").split("|")]
    if "tokens" in cells and "hidden" in cells:
        hdr = cells; continue
    if hdr and not set(line) <= set("|-: ") and len(cells) == len(hdr):
        rows.append(dict(zip(hdr, cells)))
for r in rows:
    if r.get("tokens") == "8192" and r.get("hidden") in ("7168", "4480"):
        keep = {k: v for k, v in r.items() if k in ("ws", "tp", "tokens", "hidden", "qr us", "rccl us", "qr err") or "vs rccl" in k or "SQNR" in k}
        print(keep)
PY
grep -aE "AssertionError|Traceback|FAILED|passed|failed" $OUT/d1.log | tail -10 >> $OUT/summary.txt
verdict $OUT d1 INFO "read summary.txt: fly_FP/INT* 'vs rccl' at 8192x7168 (pass >= 1.8x rs and ag, FP SQNR exact); qr err for #8968"
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
