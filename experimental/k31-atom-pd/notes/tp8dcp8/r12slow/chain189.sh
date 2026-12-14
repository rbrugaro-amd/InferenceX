#!/bin/bash
# chain189.sh: after the x0 bench ends, a qprobe env sweep on node 189 (reproducing config MODE=high EXTRA_NORMAL=3).
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
while ls runner/queue-x0 | grep -q "^hipq-bench-.*running$"; do sleep 10; done
B="MODE=high EXTRA_NORMAL=3"
echo "bash $W/notes/tp8dcp8/r12slow/qprobe_job.sh \"$B ;; $B DEBUG_HIP_DYNAMIC_QUEUES=0 ;; $B DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0 ;; $B DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=1 ;; $B DEBUG_HIP_FORCE_GRAPH_QUEUES=1 ;; $B DEBUG_HIP_FORCE_GRAPH_QUEUES=2 ;; $B DEBUG_CLR_DISABLE_ORDERING_EDGE=1 ;; $B GPU_STREAMOPS_CP_WAIT=1 ;; $B HIP_FORCE_DEV_KERNARG=1 ;; $B ROC_ACTIVE_WAIT_TIMEOUT=0\"" | runner/q x0 qprobe4
