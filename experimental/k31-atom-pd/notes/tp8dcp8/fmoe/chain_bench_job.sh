#!/bin/bash
# chain_bench_job.sh <label> [ENV=VAL ...]: chain_bench.py in the nightly image (FlyDSL 0.5.5), ext/amd-kernels on PYTHONPATH.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1; shift
OUT=$W/runs/$(date -u +%Y%m%dT%H%M%SZ)_fmoe-chain-$LABEL; mkdir -p $OUT
ENVS=""; for kv in "$@"; do ENVS="$ENVS -e $kv"; done
git -C $W/ext/amd-kernels rev-parse HEAD > $OUT/amd_kernels_commit 2>/dev/null
docker run --rm --name $CPREFIX-fmoe-chain --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --shm-size 64g -v /shared_nfs:/shared_nfs -e PYTHONPATH=$W/ext/amd-kernels -e PYTHONDONTWRITEBYTECODE=1 $ENVS \
  -v $NODE_SCRATCH/akr_cache:/root/.cache -v $OUT:/r --entrypoint bash $IMG_NIGHTLY \
  -c "cd /app && timeout ${FMOE_TIMEOUT:-1800} python3 $W/notes/tp8dcp8/fmoe/chain_bench.py /r" > $OUT/bench.log 2>&1
echo "rc=$?" >> $OUT/bench.log
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
echo "out: $OUT"; grep -a "\[fmoe\]\|Error\|error\|rc=" $OUT/bench.log | tail -20
