#!/bin/bash
# 2P PP8 + 1D DP16/EP16 full stack at C=384 (4 nodes): prefill 240 (s0) + 168 (b1), decode 190 (s1) + 189 (x0).
# overrides/endpoints-2p8-fullstack-gtttier-1d16-dspark-hiprio-c384.yaml, prefill overlay full3 (as the aborted 12-09 run).
# Waits for the three endpoints-dspark preps, then for runs/node189.free (the fusion agent is done on 189), then preps 189.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
ok() { grep -q PREP_ALL_OK runner/logs/$1-$2.log 2>/dev/null; }
bad() { grep -q "^EXIT [1-9]" runner/logs/$1-$2.log 2>/dev/null; }
until ok s0 prep-2p-fs && ok b1 prep-2p-fs && ok s1 prep-2p-fs; do
  for r in s0 b1 s1; do bad $r prep-2p-fs && { echo "$(date -u +%T) prep failed on $r"; exit 1; }; done; sleep 30; done
echo "$(date -u +%T) 240/168/190 prepped; waiting for 189"
until [ -e runs/node189.free ]; do sleep 30; done
echo "$(date -u +%T) 189 free; prepping it as decode"
printf '#!/bin/bash\nbash %s/driver/prep_node.sh decode 1 endpoints-dspark && echo PREP_ALL_OK\n' $W | runner/q x0 prep-2p-fs >/dev/null
until ok x0 prep-2p-fs; do bad x0 prep-2p-fs && { echo "$(date -u +%T) prep failed on x0"; exit 1; }; sleep 30; done
echo "$(date -u +%T) all 4 prepped; launching"
PREFILL="s0:10.245.151.128 b1:10.245.152.252" DECODE="s1:10.245.154.214 x0:10.245.146.22" SKIP_GATE=1 \
  OVERRIDE=$W/overrides/endpoints-2p8-fullstack-gtttier-1d16-dspark-hiprio-c384.yaml \
  PREFILL_OVERLAY=$W/src/overlay-k31-prefill-dspark-full3 RUN_LABEL=k31-2p-fullstack-gtttier-hiprio-c384-1h bash driver/launch_fullstack.sh
