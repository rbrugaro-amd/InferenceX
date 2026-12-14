#!/bin/bash
# chain170.sh: after the running dB bench ends, run the qlog arm (flag on, HIP queue logging) at B = 14 15 16 18.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
while ls runner/queue-dB | grep -q "^hipq-bench-.*running$"; do sleep 10; done
sleep 20
bash notes/tp8dcp8/r12slow/holdarm.sh dB 10.245.152.149 r12slow-qlog $W/src/atom-k31-tp8-decode-r6-hipq $W/overrides/nightly-tp8dcp8-1p2d-c64-k2bench-r12c-hipq-qlog.yaml 0 "14 15 16 18" ""
