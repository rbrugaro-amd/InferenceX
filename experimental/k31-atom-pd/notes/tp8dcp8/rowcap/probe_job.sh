#!/bin/bash
# probe_job.sh <label> <tree> [rows...]: compile-only probe (probe_compile.py) of one ATOM tree in the nightly image.
# Queue: runner/q s1 <name> < (echo "bash $W/notes/tp8dcp8/rowcap/probe_job.sh <label> <tree> 60 80")
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1; TREE=$2; shift 2
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_k31-rowcap-probe-$LABEL; mkdir -p $OUT
bash $DRV/prep_node.sh decode 0 nightly1204 > $OUT/prep.log 2>&1 || { echo "prep_node failed"; cat $OUT/prep.log; exit 1; }
docker run --rm --name $CPREFIX-rowcap-probe --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  --shm-size 32g -v /shared_nfs:/shared_nfs -v $TREE/atom:/app/ATOM/atom:ro -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint bash $IMG_NIGHTLY -c \
  "cd /tmp && timeout 5400 python3 $W/notes/tp8dcp8/rowcap/probe_compile.py /r.json $* && cp /r.json $OUT/probe.json" \
  > $OUT/probe.log 2>&1
echo "rc=$?" >> $OUT/probe.log
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
echo "out: $OUT"; tail -40 $OUT/probe.log
