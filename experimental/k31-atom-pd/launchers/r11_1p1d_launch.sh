#!/bin/bash
# R11 (1P1D C=32): overrides/nightly-tp8dcp8-1p1d-c32-r11.yaml = R10-2N + the r4-dsa decode flags. Same layout as
# runs/r10_1p1d_launch.sh; only the decode tree and the override change. PREFILL / DECODE default to R10-2N's nodes
# (162 s0 prefill, 190 s1 decode); set PREFILL="<runner>:<ip>" for another prefill node (e.g. the burst node).
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
PREFILL="${PREFILL:-s0:10.245.149.211}" DECODE="${DECODE:-s1:10.245.154.214}" R2=1 SKIP_GATE=1 \
  NIGHTLY_AITER="prefill $W/src/aiter-qr-rs-ag, decode $W/src/aiter-topk-longrow-ov" \
  NIGHTLY_DECODE_MOUNTS="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro" \
  PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-prefill-r5 DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r4-dsa \
  OVERRIDE=$W/overrides/nightly-tp8dcp8-1p1d-c32-r11.yaml RUN_LABEL=k31-tp8dcp8-1p1d-c32-r11 bash driver/launch_tp8dcp8.sh
