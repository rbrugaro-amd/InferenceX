#!/bin/bash
# R9: prefill 162 (s0), decode0 190 (s1), decode1 236 (b0). Waits for both new-node preps to report PREP_ALL_OK.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
until grep -q PREP_ALL_OK runner/logs/s0-prep-162.log 2>/dev/null && grep -q PREP_ALL_OK runner/logs/s1-prep-190.log 2>/dev/null; do
  for f in runner/logs/s0-prep-162.log runner/logs/s1-prep-190.log; do
    grep -q "^EXIT [1-9]" $f 2>/dev/null && { echo "$(date -u +%T) prep failed: $f"; exit 1; }
  done; sleep 30; done
echo "$(date -u +%T) preps OK; launching R9"
PREFILL="s0:10.245.149.211" DECODE="s1:10.245.154.214 b0:10.245.151.168" R2=1 SKIP_GATE=1 \
  NIGHTLY_AITER="prefill $W/src/aiter-qr-rs-ag, decode $W/src/aiter-topk-longrow-ov" \
  PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-prefill-r5 DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r2c \
  OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r9.yaml RUN_LABEL=k31-tp8dcp8-c64-r9 bash driver/launch_tp8dcp8.sh
