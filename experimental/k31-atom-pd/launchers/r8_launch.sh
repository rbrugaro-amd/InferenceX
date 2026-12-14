#!/bin/bash
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
PREFILL="b0:10.245.151.168" DECODE="s0:10.245.148.78 s1:10.245.158.53" R2=1 ROWTAIL_AITER=1 SKIP_GATE=1 \
  PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-prefill-r5 DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r2c \
  OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r8.yaml RUN_LABEL=k31-tp8dcp8-c64-r8 bash driver/launch_tp8dcp8.sh
