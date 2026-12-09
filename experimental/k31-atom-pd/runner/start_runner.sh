#!/bin/bash
# start_runner.sh <JOBID> <role>: from the login node; `spur exec` held under nohup+setsid survives this session.
J=$1; R=$2; B=/shared_nfs/rbrugaro/infx_k31_atom/runner; mkdir -p $B/queue-$R $B/logs
nohup setsid spur exec $J bash -c "exec bash $B/runner.sh $R" > $B/logs/spur-runner-$R-$J.out 2>&1 < /dev/null &
disown; echo "runner $R -> job $J (pid $!); heartbeat $B/heartbeat-$R"
