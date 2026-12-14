#!/bin/bash
# lock.sh: node-177 sharing (runs/node177.lock). Source it.
#   take_lock <job>   from the login node, before queueing: mkdir, retrying every 3 min; owner file
#   drop_lock         at the end of the node job (trap EXIT), once its containers are stopped
LOCK=/shared_nfs/rbrugaro/infx_k31_atom/runs/node177.lock
take_lock() { until mkdir $LOCK 2>/dev/null; do echo "lock held: $(cat $LOCK/owner 2>/dev/null)"; sleep 60; done
  echo "k2-bandwidth agent (K2 / mono decode), job $1, since $(date -u +%FT%TZ)" > $LOCK/owner; }
drop_lock() { rm -f $LOCK/owner; rmdir $LOCK 2>/dev/null; true; }
