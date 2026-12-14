#!/bin/bash
# D1 diagnostic 1P2D C=64 (R12b, tier 72, profile windows): prefill 240 (s0), decode0 190 (s1), decode1 168 (b1); decode tree r5-kda.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
RP=runs/20261212T0036Z_k31-tp8dcp8-c64-d1diag-1h
idle() { for r in s0 s1 b1; do ls runner/queue-$r | grep -qE "^stop-$(basename $RP).*\.done$" || return 1; done; }
until idle; do sleep 15; done
sleep 60; rm -f runner/logs/{s0,s1,b1}-prep-d1bc64.log
printf '#!/bin/bash\nbash %s/driver/prep_node.sh prefill 1 nightly1204 && echo PREP_ALL_OK\n' $W | runner/q s0 prep-d1bc64 >/dev/null
for r in s1 b1; do printf '#!/bin/bash\nbash %s/driver/prep_node.sh decode 1 nightly1204 && echo PREP_ALL_OK\n' $W | runner/q $r prep-d1bc64 >/dev/null; done
all_ok() { for r in s0 s1 b1; do grep -q PREP_ALL_OK runner/logs/$r-prep-d1bc64.log 2>/dev/null || return 1; done; }
until all_ok; do
  for r in s0 s1 b1; do grep -q "^EXIT [1-9]" runner/logs/$r-prep-d1bc64.log 2>/dev/null && { echo "$(date -u +%T) prep failed on $r"; exit 1; }; done
  sleep 20; done
echo "$(date -u +%T) preps OK; launching D1b"
PREFILL="s0:10.245.151.128" DECODE="s1:10.245.154.214 b1:10.245.152.252" R2=1 SKIP_GATE=1 \
  NIGHTLY_AITER="prefill $W/src/aiter-qr-rs-ag, decode $W/src/aiter-topk-longrow-ov" \
  NIGHTLY_DECODE_MOUNTS="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro" \
  PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-prefill-r5 DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r5-kda \
  OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-d1bdiag.yaml RUN_LABEL=k31-tp8dcp8-c64-d1bdiag bash driver/launch_tp8dcp8.sh
