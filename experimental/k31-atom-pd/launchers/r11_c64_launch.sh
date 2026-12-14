#!/bin/bash
# R11 on 1P2D C=64 (vLLM's layout): prefill 240 (s0), decode0 190 (s1), decode1 168 (b1). Waits for the three preps.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
all_ok() { for r in s0 s1 b1; do grep -q PREP_ALL_OK runner/logs/$r-prep-r11c64.log 2>/dev/null || return 1; done; }
until all_ok; do
  for r in s0 s1 b1; do grep -q "^EXIT [1-9]" runner/logs/$r-prep-r11c64.log 2>/dev/null && { echo "$(date -u +%T) prep failed on $r"; exit 1; }; done
  sleep 30; done
echo "$(date -u +%T) preps OK; launching R11 1P2D C=64"
PREFILL="s0:10.245.151.128" DECODE="s1:10.245.154.214 b1:10.245.152.252" R2=1 SKIP_GATE=1 \
  NIGHTLY_AITER="prefill $W/src/aiter-qr-rs-ag, decode $W/src/aiter-topk-longrow-ov" \
  NIGHTLY_DECODE_MOUNTS="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro" \
  PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-prefill-r5 DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r4-dsa \
  OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r11.yaml RUN_LABEL=k31-tp8dcp8-c64-r11 bash driver/launch_tp8dcp8.sh
