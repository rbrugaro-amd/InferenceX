#!/bin/bash
# lock190.sh: node-190 (runner s1) sharing with the main session's P/D runs. Source it.
#   preflight190        from the login node: the s1 queue idle (no .running/.sh) and the lock free; prints the reasons
#                       and returns 1 when the node is not free. (The brief also asked for an idle s0; at 07:29 the
#                       coordinator released 190 alone, 162 being unusable with its root disk full, so s0 is not read.)
#   take_lock190 <job>  mkdir runs/node190.lock (fails, does not wait, if held); owner file with name and time
#   drop_lock190        once this job's containers are stopped
LOCK190=/shared_nfs/rbrugaro/infx_k31_atom/runs/node190.lock
preflight190() {
  local Q=/shared_nfs/rbrugaro/infx_k31_atom/runner ok=0
  for r in s1; do
    for f in $Q/queue-$r/*.running $Q/queue-$r/*.sh; do [ -e "$f" ] && { echo "busy: $f"; ok=1; }; done
  done
  [ -e $LOCK190 ] && { echo "lock held: $(cat $LOCK190/owner 2>/dev/null)"; ok=1; }
  return $ok
}
take_lock190() { mkdir $LOCK190 2>/dev/null || { echo "lock held: $(cat $LOCK190/owner 2>/dev/null)"; return 1; }
  echo "DSA/drafter subagent (k31 r4-dsa decode A/B, standalone on 190), job $1, since $(date -u +%FT%TZ)" > $LOCK190/owner; }
drop_lock190() { rm -f $LOCK190/owner; rmdir $LOCK190 2>/dev/null; true; }
