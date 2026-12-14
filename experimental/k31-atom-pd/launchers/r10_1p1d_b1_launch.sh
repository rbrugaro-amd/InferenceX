#!/bin/bash
# R10-2N on burst node 243 (prefill, b1) + 190 (decode, s1); 162 unusable (root disk full). Waits for 243's prep and for
# node 190 to be free (no runs/node190.lock, no .running/.sh jobs on s1).
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
until grep -q PREP_ALL_OK runner/logs/b1-prep-new.log 2>/dev/null; do
  grep -q "^EXIT [1-9]" runner/logs/b1-prep-new.log 2>/dev/null && { echo "$(date -u +%T) prep failed"; exit 1; }; sleep 30; done
echo "$(date -u +%T) 243 prep OK"
until [ ! -e runs/node190.lock ] && ! ls runner/queue-s1 | grep -qE '\.(running|sh)$'; do sleep 30; done
echo "$(date -u +%T) 190 free; launching R10-2N"
PREFILL="b1:10.245.159.222" DECODE="s1:10.245.154.214" R2=1 SKIP_GATE=1 \
  NIGHTLY_AITER="prefill $W/src/aiter-qr-rs-ag, decode $W/src/aiter-topk-longrow-ov" \
  NIGHTLY_DECODE_MOUNTS="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro" \
  PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-prefill-r5 DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r3-fmoe \
  OVERRIDE=$W/overrides/nightly-tp8dcp8-1p1d-c32-r10.yaml RUN_LABEL=k31-tp8dcp8-1p1d-c32-r10 bash driver/launch_tp8dcp8.sh
