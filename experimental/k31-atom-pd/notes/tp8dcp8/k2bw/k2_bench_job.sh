#!/bin/bash
# k2_bench_job.sh <label> <tree> [ENV=VAL ...]: notes/tp8dcp8/k2bw/k2_bench.py in the nightly image with <tree>/atom over
# /app/ATOM/atom, 8 GPUs. ENV=VAL pairs go into the container (K2B_* bench knobs, ATOM_* kernel flags).
# Out: runs/<UTC>_k2bw-<label>/ (k2_bench.json, bench.log). Drops the node-177 lock at exit (taken by the caller).
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
source $W/notes/tp8dcp8/k2bw/lock.sh
trap 'docker rm -f $CPREFIX-k2bw >/dev/null 2>&1; [ "${KEEP_LOCK:-0}" = 1 ] || drop_lock' EXIT
LABEL=$1; TREE=$2; shift 2
OUT=$W/runs/$(date -u +%Y%m%dT%H%M%SZ)_k2bw-$LABEL; mkdir -p $OUT
ENVS=""; for kv in "$@"; do ENVS="$ENVS -e $kv"; done
echo "tree $TREE ($(git -C $TREE rev-parse --short HEAD) $(git -C $TREE status --short | wc -l) dirty) env: $*" > $OUT/params
bash $DRV/prep_node.sh decode 0 nightly1204 > $OUT/prep.log 2>&1 || { echo "prep_node failed"; cat $OUT/prep.log; exit 1; }
docker run --rm --name $CPREFIX-k2bw --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --shm-size 64g -v /shared_nfs:/shared_nfs -v $TREE/atom:/app/ATOM/atom:ro -e PYTHONDONTWRITEBYTECODE=1 $ENVS \
  -v $NODE_SCRATCH/flydsl_cache_k2bw:/app/aiter-test/aiter/jit/flydsl_cache -v $OUT:/r \
  --entrypoint bash $IMG_NIGHTLY -c "cd /app && timeout ${K2B_TIMEOUT:-2400} python3 $W/notes/tp8dcp8/k2bw/k2_bench.py /r" \
  > $OUT/bench.log 2>&1
echo "rc=$?" >> $OUT/bench.log
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
echo "out: $OUT"; grep -a "\[k2b\]\|Error\|error" $OUT/bench.log | tail -40
