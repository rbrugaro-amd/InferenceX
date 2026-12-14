#!/bin/bash
# snapshot_loop_vllm.sh <run_dir> [period_s]: copy of driver/snapshot_loop.sh for the vLLM layout (server, UMBP service
# and router logs; no ATOM dashboard). Every period, copies the run's logs (plain reads) into <run_dir>/snapshot/
# (each refresh replaces the last). Stops when the client exits, after a final copy to <run_dir>/final_snapshot/.
RUN_DIR=$1; P=${2:-600}
S=$RUN_DIR/snapshot
copy() {
  local N=$1; rm -rf $N; mkdir -p $N
  for d in $(cd $RUN_DIR && ls -d prefill* decode* router 2>/dev/null); do
    mkdir -p $N/$d; cp $RUN_DIR/$d/*.log $RUN_DIR/$d/command.txt $N/$d/ 2>/dev/null
    [ -d $RUN_DIR/$d/umbp_svc ] && cp -r $RUN_DIR/$d/umbp_svc $N/$d/ 2>/dev/null
  done
  cp $RUN_DIR/client.log $RUN_DIR/arm.log $N/ 2>/dev/null; cp -r $RUN_DIR/results $N/results 2>/dev/null
  date -u +%H:%MZ > $N/SNAPSHOT_TIME
}
while :; do
  copy $S.new; rm -rf $S.old; [ -d $S ] && mv $S $S.old; mv $S.new $S; rm -rf $S.old
  if grep -q "client exit" $RUN_DIR/arm.log 2>/dev/null; then copy $RUN_DIR/final_snapshot; break; fi
  sleep $P
done
