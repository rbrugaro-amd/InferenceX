#!/bin/bash
# R12 1P2D C=64: prefill 240 (s0), decode0 190 (s1), decode1 168 (b1). Decode tree r6-hipq (r5-kda + #2604 port).
# Waits for the 4-node run (runs/*_k31-2p-fullstack-gtttier-hiprio-c384-1h) to finish and its servers to stop, then
# re-preps the three nodes as nightly1204 (images present; quick) and launches.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
R4=$(ls -td runs/*_k31-2p-fullstack-gtttier-hiprio-c384-1h | head -1)
until ls $R4/results/*.json >/dev/null 2>&1 || grep -q "client exit" $R4/arm.log 2>/dev/null; do sleep 30; done
echo "$(date -u +%T) 4-node client done ($R4)"
idle() { for r in s0 s1 b1 x0; do ls runner/queue-$r | grep -E "^stop-$(basename $R4).*\.done$" -q || return 1; done; }
until idle; do sleep 30; done
echo "$(date -u +%T) 4-node servers stopped; prepping 240/190/168"
sleep 60  # containers can still hold VRAM right after stop (21:57 prep refused: GPUs hold 437 GiB)
rm -f runner/logs/{s0,s1,b1}-prep-r12c64.log
printf '#!/bin/bash\nbash %s/driver/prep_node.sh prefill 1 nightly1204 && echo PREP_ALL_OK\n' $W | runner/q s0 prep-r12c64 >/dev/null
for r in s1 b1; do printf '#!/bin/bash\nbash %s/driver/prep_node.sh decode 1 nightly1204 && echo PREP_ALL_OK\n' $W | runner/q $r prep-r12c64 >/dev/null; done
all_ok() { for r in s0 s1 b1; do grep -q PREP_ALL_OK runner/logs/$r-prep-r12c64.log 2>/dev/null || return 1; done; }
until all_ok; do
  for r in s0 s1 b1; do grep -q "^EXIT [1-9]" runner/logs/$r-prep-r12c64.log 2>/dev/null && { echo "$(date -u +%T) prep failed on $r"; exit 1; }; done
  sleep 30; done
echo "$(date -u +%T) preps OK; launching R12 1P2D C=64"
PREFILL="s0:10.245.151.128" DECODE="s1:10.245.154.214 b1:10.245.152.252" R2=1 SKIP_GATE=1 \
  NIGHTLY_AITER="prefill $W/src/aiter-qr-rs-ag, decode $W/src/aiter-topk-longrow-ov" \
  NIGHTLY_DECODE_MOUNTS="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro" \
  PREFILL_ATOM_SRC=$W/src/atom-k31-tp8-prefill-r5 DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r6-hipq \
  OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r12.yaml RUN_LABEL=k31-tp8dcp8-c64-r12 bash driver/launch_tp8dcp8.sh
