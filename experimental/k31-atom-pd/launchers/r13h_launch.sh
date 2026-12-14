#!/bin/bash
# R13h on 109/202/163 after R13-g1c's stop; stall hook on n1.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
RP=runs/20261212T2251Z_k31-tp8dcp8-c64-r13g1c-1h
stopped() { for r in n1 n2 n4; do ls runner/queue-$r | grep -qE "^stop-$(basename $RP).*\.done$" || return 1; done; }
until stopped; do sleep 15; done
sleep 60
PREFILL_SRC=$W/src/atom-k31-tp8-prefill-r6-1s OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r13h.yaml RUN_LABEL=k31-tp8dcp8-c64-r13h bash runs/r13_launch.sh n1:10.245.159.200 n2:10.245.144.202 n4:10.245.150.28
R=$(ls -td $W/runs/*_k31-tp8dcp8-c64-r13h-1h | head -1); echo "run $R"
echo "bash $W/notes/prefill_hang/stall_hook.sh $R 30" | runner/q n1 stallhook-$(basename $R) >/dev/null && echo "stall hook queued"
