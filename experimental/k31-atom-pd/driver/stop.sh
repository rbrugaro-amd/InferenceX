#!/bin/bash
# stop.sh <run_dir>: from the login node. Queues removal of every infx-* container on the run's nodes and hands the
# root-written files in the run directory back to the user, with whichever pinned image the node holds.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
RUN_DIR=$1
source $RUN_DIR/TOPOLOGY
U=$(id -u):$(id -g)
for e in $PREFILL $DECODE; do
  cat <<CMD | $RUNNER_DIR/q ${e%%:*} stop-$(basename $RUN_DIR)-$(date -u +%H%M%S)
docker ps -a --format '{{.Names}}' | grep '^$CPREFIX-' | xargs -r docker rm -f
for img in $IMG_NIGHTLY $IMG_PREFILL $IMG_DECODE; do
  docker image inspect \$img >/dev/null 2>&1 && { docker run --rm -v $RUN_DIR:/r --entrypoint chown \$img -R $U /r; exit 0; }
done
echo "no pinned image to chown with"; exit 1
CMD
done
