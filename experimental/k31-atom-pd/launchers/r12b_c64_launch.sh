#!/bin/bash
# R12b 1P2D C=64 (R12 minus #2604): prefill 240 (s0), decode0 190 (s1), decode1 168 (b1); decode tree r5-kda.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
RP=$(ls -td runs/*_k31-tp8dcp8-c64-r12-1h | head -1)
idle() { for r in s0 s1 b1; do ls runner/queue-$r | grep -qE "^stop-$(basename $RP).*\.done$" || return 1; done; }
until idle; do sleep 15; done
sleep 60; rm -f runner/logs/{s0,s1,b1}-prep-r12bc64.log
printf '#!/bin/bash\nbash %s/driver/prep_node.sh prefill 1 nightly1204 && echo PREP_ALL_OK\n' $W | runner/q s0 prep-r12bc64 >/dev/null
for r in s1 b1; do printf '#!/bin/bash\nbash %s/driver/prep_node.sh decode 1 nightly1204 && echo PREP_ALL_OK\n' $W | runner/q $r prep-r12bc64 >/dev/null; done
all_ok() { for r in s0 s1 b1; do grep -q PREP_ALL_OK runner/logs/$r-prep-r12bc64.log 2>/dev/null || return 1; done; }
until all_ok; do
  for r in s0 s1 b1; do grep -q "^EXIT [1-9]" runner/logs/$r-prep-r12bc64.log 2>/dev/null && { echo "$(date -u +%T) prep failed on $r"; exit 1; }; done
  sleep 20; done
echo "$(date -u +%T) preps OK; launching R12b"
PREFILL="s0:10.245.151.128" DECODE="s1:10.245.154.214 b1:10.245.152.252" R2=1 SKIP_GATE=1 \
  NIGHTLY_AITER="prefill $W/src/aiter-qr-rs-ag, decode $W/src/aiter-topk-longrow-ov" \
  NIGHTLY_DECODE_MOUNTS="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro" \
  PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-prefill-r5 DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r5-kda \
  OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r12b.yaml RUN_LABEL=k31-tp8dcp8-c64-r12b bash driver/launch_tp8dcp8.sh
