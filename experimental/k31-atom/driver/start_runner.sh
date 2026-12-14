#!/bin/bash
# start_runner.sh <slurm_jobid> <role>: from the login node; spur exec has no detach, so it is held under nohup+setsid.
set -eo pipefail
source "$SITE_ENV"
J=$1; R=$2
mkdir -p $RUNNER_DIR/queue-$R $RUNNER_DIR/logs
nohup setsid spur exec $J bash -c "exec bash $DRV/runner.sh $RUNNER_DIR $R" > $RUNNER_DIR/logs/spur-runner-$R-$J.out 2>&1 < /dev/null &
disown; echo "runner $R -> job $J; heartbeat $RUNNER_DIR/heartbeat-$R"
