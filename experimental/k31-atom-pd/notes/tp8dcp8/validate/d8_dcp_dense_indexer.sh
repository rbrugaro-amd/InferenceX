#!/bin/bash
# D8 (plan item #10, group C): solo prefill on the DCP dense-indexer tree (port of infx/k31-dspark-ep-prefill-dsa), long
# steps at 400K and 600K context + real-AL GSM8K 400. From the login node (~1 h):
#   RUNNER=<role> IP=<ip> TREE=<detached worktree of that branch> [SERVER_ENV="<its flags>"] bash .../d8_dcp_dense_indexer.sh
# Pass: -8% at 400K against the same phases on the r2 tree (run this script once with TREE=$PWD/src/atom-k31-tp8-prefill-r2
# as the reference arm); recall as on PP8 (the branch's recall test, D0-style).
set -eo pipefail
[ -n "$TREE" ] || { echo "d8: TREE is required (the DCP dense-indexer tree, or the r2 tree for the reference arm)"; exit 2; }
export PHASES=${PHASES:-"warm long@LONG_CTX=409600 long@LONG_CTX=614400"} GSM8K_N=${GSM8K_N:-400} GSM8K_MIN=${GSM8K_MIN:-0.98}
exec bash /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/solo_prefill.sh ${LABEL:-k31-tp8-d8-dcp-dense-indexer}
