#!/bin/bash
# kbench_job.sh <label> <overlay_dir|none> "<variant[@ENV=V]> ..." [bench args...]: decode top-k long-row microbench
# (topk_longrow_bench.py) in the nightly image, one variant per GPU in parallel. <overlay_dir> is an aiter overlay
# (mounts.env, make_aiter_overlay.sh) or "none" for the image's aiter. "variant@ENV=V+ENV2=V2" runs the variant with ENV=V and ENV2=V2.
# KB_DIST (optional) is passed to every variant (topk_longrow_bench.py logits).
# Results: runs/<UTC>_k31-longrow-kbench-<label>/<variant>.jsonl
# Queue: runner/q b1 <name> < <(echo "bash $W/notes/tp8dcp8/longrow/kbench_job.sh <label> none 'default single'")
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1; OV=$2; VARIANTS=$3; shift 3
OUT=$W/runs/$(date -u +%Y%m%dT%H%MZ)_k31-longrow-kbench-$LABEL; mkdir -p $OUT
bash $DRV/prep_node.sh decode 0 nightly1204 > $OUT/prep.log 2>&1 || { echo "prep_node failed"; cat $OUT/prep.log; exit 1; }
AITER_EXTRA_MOUNTS=""; [ "$OV" = none ] || source $OV/mounts.env
echo "overlay=$OV variants=$VARIANTS args=$*" > $OUT/PARAMS
B=$W/notes/tp8dcp8/longrow/topk_longrow_bench.py
g=0; pids=""
for vv in $VARIANTS; do
  v=${vv%%@*}; envarg=""; [ "$v" = "$vv" ] || for e in $(echo "${vv#*@}" | tr '+' ' '); do envarg="$envarg -e $e"; done
  tag=$(echo "$vv" | sed 's/[:@=]/_/g')
  docker run --rm --name $CPREFIX-longrow-kb$g --network host --ipc host --device /dev/kfd --device /dev/dri \
    --group-add video --shm-size 16g -e HIP_VISIBLE_DEVICES=$g -e PYTHONDONTWRITEBYTECODE=1 ${KB_DIST:+-e KB_DIST=$KB_DIST} $envarg \
    -v /shared_nfs:/shared_nfs $AITER_EXTRA_MOUNTS --entrypoint bash $IMG_NIGHTLY -c \
    "cd /app/aiter-test && md5sum aiter/ops/topk_decode_gate.py aiter/ops/flydsl/kernels/topk/topk_per_row_decode.py aiter/ops/flydsl/topk/topk_per_row.py; timeout 3000 python3 $B $v /r.jsonl $* ; rc=\$?; cp /r.jsonl $OUT/$tag.jsonl 2>/dev/null; echo rc=\$rc" \
    > $OUT/$tag.log 2>&1 &
  pids="$pids $!"; g=$((g + 1))
done
wait $pids
docker run --rm -v $OUT:/r --entrypoint chown $IMG_NIGHTLY -R $(id -u):$(id -g) /r 2>/dev/null || true
echo "out: $OUT"; for f in $OUT/*.log; do echo "== $f"; grep -v '^{' $f | tail -5; done
