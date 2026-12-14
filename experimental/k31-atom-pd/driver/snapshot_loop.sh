#!/bin/bash
# snapshot_loop.sh <run_dir> [period_s]: on a stable node. Every period, copies the run's logs (plain reads: cp opens
# read-only, takes no locks, the writers keep appending) into <run_dir>/snapshot/ (each refresh replaces the last) and
# renders <run_dir>/snapshot/dashboard_latest.png from that copy at low priority. Stops when the client exits.
RUN_DIR=$1; P=${2:-900}; W=/shared_nfs/rbrugaro/infx_k31_atom
S=$RUN_DIR/snapshot
while :; do
  T=$(date -u +%H:%MZ); N=$S.new; rm -rf $N; mkdir -p $N
  for d in $(cd $RUN_DIR && ls -d prefill* decode* router 2>/dev/null); do mkdir -p $N/$d; cp $RUN_DIR/$d/*.log $N/$d/ 2>/dev/null; done
  cp $RUN_DIR/client.log $RUN_DIR/arm.log $N/ 2>/dev/null; cp -r $RUN_DIR/results $N/results 2>/dev/null
  nice -n 19 $W/scratch/vizenv/bin/python $W/src/tools/visualize_atom_logs_PD.py $N -o $N/dashboard_latest.png \
    -l "$(basename $RUN_DIR) @ $T" > $N/dashboard.log 2>&1
  echo "$T" > $N/SNAPSHOT_TIME
  rm -rf $S.old; [ -d $S ] && mv $S $S.old; mv $N $S; rm -rf $S.old
  grep -q "client exit" $RUN_DIR/arm.log 2>/dev/null && break
  sleep $P
done
