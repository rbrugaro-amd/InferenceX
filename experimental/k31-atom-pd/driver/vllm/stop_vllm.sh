#!/bin/bash
# stop_vllm.sh <run_dir>: from the login node. Queues, on every node of the run, removal of the infx-vllm-* containers
# (servers, router, UMBP master/pool), removal of the node-local UMBP socket dir, and a chown of the root-written run
# files back to the user. The UMBP pool's 1.8 TB is anonymous memory: it is freed when its container exits.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/vllm/vllm.env
RUN_DIR=$(readlink -f $1)
source $RUN_DIR/TOPOLOGY
U=$(id -u):$(id -g)
for e in $PREFILL $DECODE; do
  cat <<CMD | $RUNNER_DIR/q ${e%%:*} stop-$(basename $RUN_DIR)-$(date -u +%H%M%S)
docker ps -a --format '{{.Names}}' | grep '^$VLLM_CPREFIX-' | xargs -r docker rm -f
docker run --rm -v $UMBP_HOST_DIR:/u --entrypoint rm $VLLM_IMG -rf /u/k31-$(basename $RUN_DIR)
docker run --rm -v $RUN_DIR:/r --entrypoint chown $VLLM_IMG -hR $U /r
docker ps --format '{{.Names}}'
CMD
done
