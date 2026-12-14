#!/bin/bash
# client_rerun.sh <run_dir>: on the arm node. Re-runs only the AgentX client of a run against its live servers (e.g. after
# AgentX aborted on one failed warmup request). Keeps the previous attempt as arm_attemptN.log / client_attemptN.log /
# results_attemptN, so snapshot_loop.sh and the dashboard see a fresh arm.log and results/.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
RUN_DIR=$1; PLAN=$RUN_DIR/plan.json
n=1; while [ -e $RUN_DIR/arm_attempt$n.log ]; do n=$((n+1)); done
mv $RUN_DIR/arm.log $RUN_DIR/arm_attempt$n.log; mv $RUN_DIR/client.log $RUN_DIR/client_attempt$n.log
[ -d $RUN_DIR/results ] && mv $RUN_DIR/results $RUN_DIR/results_attempt$n
say() { echo "$(date -u +%T) arm: $*" | tee -a $RUN_DIR/arm.log; }
EXP=$(python3 -c "import json;print(json.load(open('$PLAN'))['recipe'])")
mkdir -p $RUN_DIR/results $NODE_SCRATCH/agentx-runtime $W/hf-home $NODE_SCRATCH/tmp
# aiperf copies the dataset mmap to $TMPDIR; node root disks (/tmp) fill up (162 at 100% on 2026-12-11)
export TMPDIR=$NODE_SCRATCH/tmp
say "client rerun (attempt $((n+1))) against the live servers: AgentX C$(python3 -c "import json;print(json.load(open('$PLAN'))['conc'])") -> $RUN_DIR/results"
(
  set -a
  eval "$(python3 -c "
import json,shlex
for k,v in json.load(open('$PLAN'))['client_env'].items(): print(f'{k}={shlex.quote(v)}')
")"
  RESULT_DIR=$RUN_DIR/results RESULT_FILENAME=$EXP AGENTIC_OUTPUT_DIR=$RUN_DIR/results
  AIPERF_RUNTIME_DIR=$NODE_SCRATCH/agentx-runtime HF_HOME=$W/hf-home
  set +a
  cd $INFX_REPO && bash benchmarks/srt_agentic.sh
) > $RUN_DIR/client.log 2>&1 && rc=0 || rc=$?
say "client exit $rc; results in $RUN_DIR/results"
exit $rc
