#!/bin/bash
# R10-2N: overrides/nightly-tp8dcp8-1p1d-c32-r10.yaml on 162 (prefill, s0) + 190 (decode, s1).
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
PREFILL="s0:10.245.149.211" DECODE="s1:10.245.154.214" R2=1 SKIP_GATE=1 \
  NIGHTLY_AITER="prefill $W/src/aiter-qr-rs-ag, decode $W/src/aiter-topk-longrow-ov" \
  NIGHTLY_DECODE_MOUNTS="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro" \
  PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-prefill-r5 DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r3-fmoe \
  OVERRIDE=$W/overrides/nightly-tp8dcp8-1p1d-c32-r10.yaml RUN_LABEL=k31-tp8dcp8-1p1d-c32-r10 bash driver/launch_tp8dcp8.sh
