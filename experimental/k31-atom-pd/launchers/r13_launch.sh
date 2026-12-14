#!/bin/bash
# r13_launch.sh PREFILL_ROLE:IP DECODE_ROLE_A:IP DECODE_ROLE_B:IP -- R13 1P2D C=64 (overrides/nightly-tp8dcp8-1p2d-c64-r13.yaml).
# Prefill tree r6-4372, decode tree r6-hipq. Assumes the three nodes are prepped (runner/logs/<role>-prep-next.log PREP_ALL_OK).
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
P=$1; DA=$2; DB=$3
[ -n "$DB" ] || { echo "usage: r13_launch.sh p_role:ip dA_role:ip dB_role:ip"; exit 2; }
for x in $P $DA $DB; do case $x in *10.245.151.168*) echo "REFUSING node 240"; exit 2;; esac; done
echo "$(date -u +%T) launching R13: prefill $P decodes $DA $DB"
PREFILL="$P" DECODE="$DA $DB" R2=1 SKIP_GATE=1 \
  NIGHTLY_AITER="prefill $W/src/aiter-qr-rs-ag, decode $W/src/aiter-topk-longrow-ov" \
  NIGHTLY_DECODE_MOUNTS="-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro" \
  PREFILL_ATOM_SRC=${PREFILL_SRC:-$W/src/atom-k31-tp8-prefill-r6-4372} DECODE_ATOM_SRC=$W/src/atom-k31-tp8-decode-r6-hipq \
  OVERRIDE=${OVERRIDE:-$W/overrides/nightly-tp8dcp8-1p2d-c64-r13.yaml} RUN_LABEL=${RUN_LABEL:-k31-tp8dcp8-c64-r13} bash driver/launch_tp8dcp8.sh
