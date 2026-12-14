#!/bin/bash
# R13 1P2D C=64 = R12b + the #2604 fix, only if the fix agent writes runs/r13_fix_ready (one line DECODE_ATOM_SRC=...)
# by 01:45 UTC. Waits for R12b's servers to stop. Prefill 240 (s0), decodes 190 (s1) + 168 (b1). Hard stop by a watcher at 04:00.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
until [ -e runs/r13_fix_ready ]; do
  [ "$(date -u +%H%M)" -ge 0145 ] && [ "$(date -u +%H%M)" -lt 1200 ] && { echo "$(date -u +%T) no validated fix by 01:45; R13 not launched"; exit 0; }
  sleep 30; done
SRC=$(sed -n 's/^DECODE_ATOM_SRC=//p' runs/r13_fix_ready | head -1)
[ -d "$SRC" ] && [ -f overrides/nightly-tp8dcp8-1p2d-c64-r13.yaml ] || { echo "$(date -u +%T) fix flag present but tree '$SRC' or r13 override missing"; exit 1; }
echo "$(date -u +%T) fix ready: $SRC"
RB=runs/20261211T2307Z_k31-tp8dcp8-c64-r12b-1h
idle() { for r in s0 s1 b1; do ls runner/queue-$r | grep -qE "^stop-$(basename $RB).*\.done$" || return 1; done; }
until idle; do sleep 15; done
sleep 60; rm -f runner/logs/{s0,s1,b1}-prep-r13c64.log
printf '#!/bin/bash\nbash %s/driver/prep_node.sh prefill 1 nightly1204 && echo PREP_ALL_OK\n' $W | runner/q s0 prep-r13c64 >/dev/null
for r in s1 b1; do printf '#!/bin/bash\nbash %s/driver/prep_node.sh decode 1 nightly1204 && echo PREP_ALL_OK\n' $W | runner/q $r prep-r13c64 >/dev/null; done
all_ok() { for r in s0 s1 b1; do grep -q PREP_ALL_OK runner/logs/$r-prep-r13c64.log 2>/dev/null || return 1; done; }
until all_ok; do
  for r in s0 s1 b1; do grep -q "^EXIT [1-9]" runner/logs/$r-prep-r13c64.log 2>/dev/null && { echo "$(date -u +%T) prep failed on $r"; exit 1; }; done
  sleep 20; done
echo "$(date -u +%T) preps OK; launching R13"
PREFILL="s0:10.245.151.128" DECODE="s1:10.245.154.214 b1:10.245.152.252" R2=1 SKIP_GATE=1 \
  NIGHTLY_AITER="prefill $W/src/aiter-qr-rs-ag, decode $W/src/aiter-topk-longrow-ov" \
  NIGHTLY_DECODE_MOUNTS="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro" \
  PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-prefill-r5 DECODE_ATOM_SRC=$SRC \
  OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r13.yaml RUN_LABEL=k31-tp8dcp8-c64-r13 bash driver/launch_tp8dcp8.sh
