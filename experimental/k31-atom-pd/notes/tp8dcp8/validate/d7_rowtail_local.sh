#!/bin/bash
# D7 (plan items #8 + #9 [+ #12], group C): solo prefill on the branch that computes the router gate + latent down and
# the AttnRes mix on local rows. 136K trace + real-AL GSM8K 400. From the login node (~1 h):
#   RUNNER=<role> IP=<ip> TREE=<detached worktree of that branch> [SERVER_ENV="<its flags>"] bash .../d7_rowtail_local.sh
# Pass: bitwise vs the current tree on a 1-node trace (the branch's own tests) or GSM8K >= 0.98; -10% per 8K step or better.
set -eo pipefail
[ -n "$TREE" ] || { echo "d7: TREE (the group C items #8/#9 tree) is required; it does not exist yet"; exit 2; }
export PHASES=${PHASES:-"warm profile@PROF_CTX=136000"} GSM8K_N=${GSM8K_N:-400} GSM8K_MIN=${GSM8K_MIN:-0.98}
exec bash /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/solo_prefill.sh ${LABEL:-k31-tp8-d7-rowtail-local}
