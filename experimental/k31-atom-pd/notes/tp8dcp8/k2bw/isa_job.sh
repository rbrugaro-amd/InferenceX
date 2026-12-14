#!/bin/bash
# isa_job.sh <label> <tree> <rows...>: dump_isa.py in the nightly image (GPU visible for the compile). Holds no lock itself.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1; TREE=$2; shift 2
OUT=$W/runs/$(date -u +%Y%m%dT%H%M%SZ)_k2bw-isa-$LABEL; mkdir -p $OUT
docker run --rm --name $CPREFIX-k2bw-isa --network host --ipc host --device /dev/kfd --device /dev/dri --group-add video \
  -v /shared_nfs:/shared_nfs -v $TREE/atom:/app/ATOM/atom:ro -e PYTHONDONTWRITEBYTECODE=1 -v $OUT:/r \
  --entrypoint bash $IMG_NIGHTLY -c "cd /app && python3 $W/notes/tp8dcp8/k2bw/dump_isa.py /r $*" > $OUT/isa.log 2>&1
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
echo "out: $OUT"; tail -5 $OUT/isa.log
