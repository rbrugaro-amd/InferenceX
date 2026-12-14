#!/bin/bash
# qprobe_job.sh "<ENV1> ;; <ENV2> ;; ...": run qprobe.py on GPU 0 in the nightly image once per env set.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
D=/shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/r12slow
IFS=';;' read -ra SETS <<< "$1"
for s in "${SETS[@]}"; do
  [ -z "${s// }" ] && continue
  envs=""; for kv in $s; do envs="$envs -e $kv"; done
  echo "=== $s"
  timeout 600 docker run --rm --name $CPREFIX-qprobe --network host --device /dev/kfd --device /dev/dri --group-add video \
    --ipc host -e HIP_VISIBLE_DEVICES=${GPU:-0} $envs -v $D:/p:ro --entrypoint python3 $IMG_NIGHTLY -I /p/qprobe.py > $D/out/$(echo $s | tr " =" "_-").log 2>&1; grep -a -E "^(MODE|ms:|slow|cumask)" $D/out/$(echo $s | tr " =" "_-").log
done
