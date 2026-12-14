#!/bin/bash
# D4: the R2 3-node run (plan section 3): Phase A real-AL GSM8K 400 gate, Phase B synthetic AL 3.363, AgentX C=64, 1 h.
# From the login node, detached (3 nodes, ~2.2 h):
#   PREFILL="<p>:<ip>" DECODE="<dA>:<ipA> <dB>:<ipB>" setsid nohup bash notes/tp8dcp8/validate/d4_r2_launch.sh > /tmp/k31-tp8-r2.log 2>&1 &
# R2=1 selects src/atom-k31-tp8-prefill-r2 (prefill), src/atom-k31-tp8-decode-r2 (decodes), the R2 override and the TP8
# GEMM tables. VARIANT=norowshard (D2 passed) / supersede picks the sibling override; MONO_OFF=1 (D3 failed) keeps the
# r2 decode tree with the mono flag dropped (plain C64 decode env); OVERRIDE wins over both.
set -eo pipefail
W=/shared_nfs/rbrugaro/infx_k31_atom
for v in PREFILL DECODE; do [ -n "${!v}" ] || { echo "d4: $v is required"; exit 2; }; done
case ${VARIANT:-} in
  "") OVR=$W/overrides/nightly-tp8dcp8-1p2d-c64-r2.yaml ;;
  norowshard|supersede) OVR=$W/overrides/nightly-tp8dcp8-1p2d-c64-r2-$VARIANT.yaml ;;
  *) echo "d4: VARIANT must be empty, norowshard or supersede"; exit 2 ;;
esac
if [ "${MONO_OFF:-0}" = 1 ] && [ -z "$OVERRIDE" ]; then
  mkdir -p $W/runs/overrides-generated
  G=$W/runs/overrides-generated/$(basename $OVR .yaml)-monooff.yaml
  sed -e 's/^name_suffix: \(.*\)$/name_suffix: \1-monooff/' -e 's/^\( *ATOM_K3_MONO_DCP_PD_DECODE:\).*/\1 null/' $OVR > $G
  OVR=$G
fi
export R2=1 TP8_GEMM=1 OVERRIDE=${OVERRIDE:-$OVR} RUN_LABEL=${RUN_LABEL:-k31-tp8dcp8-c64-r2${VARIANT:+-$VARIANT}}
exec bash $W/driver/launch_tp8dcp8.sh
