#!/bin/bash
# R10 = R9 + ATOM_K3_AKR_MOE=1 on the decode (fused latent-MoE chain, decode tree src/atom-k31-tp8-decode-r3-fmoe, the
# amd_kernels checkout mounted on the decode nodes only). Prefill 162 (s0), decode0 190 (s1), decode1 the new burst node
# (b1). Waits for the new node's prep to report PREP_ALL_OK. Fill <NEWNODE_IP> before launching.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
NEWNODE_IP="<NEWNODE_IP>"
case "$NEWNODE_IP" in *NEWNODE*|"") echo "r10_launch: set NEWNODE_IP (decode1, runner b1) first"; exit 2;; esac
until grep -q PREP_ALL_OK runner/logs/b1-prep-new.log 2>/dev/null; do
  for f in runner/logs/b1-prep-new.log; do
    grep -q "^EXIT [1-9]" $f 2>/dev/null && { echo "$(date -u +%T) prep failed: $f"; exit 1; }
  done; sleep 30; done
echo "$(date -u +%T) prep OK; launching R10"
PREFILL="s0:10.245.149.211" DECODE="s1:10.245.154.214 b1:$NEWNODE_IP" R2=1 SKIP_GATE=1 \
  NIGHTLY_AITER="prefill $W/src/aiter-qr-rs-ag, decode $W/src/aiter-topk-longrow-ov" \
  NIGHTLY_DECODE_MOUNTS="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro" \
  PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-prefill-r5 DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r3-fmoe \
  OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r10.yaml RUN_LABEL=k31-tp8dcp8-c64-r10 bash driver/launch_tp8dcp8.sh
