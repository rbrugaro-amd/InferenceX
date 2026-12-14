#!/bin/bash
# R13-g1 on 109 (prefill, n1) + 202 + 163 (decodes); starts the stall hook on n1 once the run dir exists.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r13g1.yaml RUN_LABEL=k31-tp8dcp8-c64-r13g1 bash runs/r13_launch.sh n1:10.245.159.200 n2:10.245.144.202 n4:10.245.150.28
R=$(ls -td $W/runs/*_k31-tp8dcp8-c64-r13g1-1h | head -1); echo "run $R"
echo "bash $W/notes/prefill_hang/stall_hook.sh $R 60" | runner/q n1 stallhook-$(basename $R) >/dev/null && echo "stall hook queued on n1"
