#!/bin/bash
# stop.sh <run_dir>: from the login node; removes the run's containers and hands root-written files back to the user.
set -eo pipefail
source "$SITE_ENV"
RUN_DIR=$1
source $RUN_DIR/TOPOLOGY
IMAGE=$(python3 -c "import json;print(json.load(open('$RUN_DIR/plan.json'))['image'])")
U=$(id -u):$(id -g)
for e in $PREFILL $DECODE; do
  cat <<CMD | $DRV/q ${e%%:*} stop-$(basename $RUN_DIR)-$(date -u +%H%M%S)
docker ps -a --format '{{.Names}}' | grep '^$CPREFIX-' | xargs -r docker rm -f
docker run --rm -v $RUN_DIR:/r --entrypoint chown $IMAGE -R $U /r
CMD
done
