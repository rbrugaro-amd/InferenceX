#!/bin/bash
# hold.sh <job> <cmd...>: from the login node, one GPU job on node 190 under the lock: preflight190, take_lock190,
# run <cmd> (which queues node jobs and waits for them), and the lock stays held (the bench's node job drops it unless
# DROP=0; unit jobs never touch it). Usage examples (W = /shared_nfs/rbrugaro/infx_k31_atom):
#   unit:  echo "bash $W/notes/tp8dcp8/dsa/unit_job.sh r4 $W/src/atom-k31-tp8-decode-r4-dsa" | $W/runner/q s1 dsa-unit-r4
#   bench: DROP=0 RUNNER=s1 IP=10.245.154.214 TREE=... OVR=... LABEL=... BS="8 16 24" PROF_BS=16 \
#          NIGHTLY_EXTRA_MOUNTS=... NIGHTLY_AITER="decode .../aiter-topk-longrow-ov" bash bench_server190.sh
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/dsa/lock190.sh
preflight190 || exit 1
take_lock190 "$1" || exit 1
echo "lock taken for $1: $(cat $LOCK190/owner)"
