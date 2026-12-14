#!/bin/bash
# D5 (plan item #3, group C): solo prefill on a tree whose TpRowShard scatter/gather uses the aiter QR RS / Lamport AG
# (env ATOM_K3_ROW_TAIL_COMM=nccl|ca|qr|fly on infx/k31-tp8dcp8-rowtail-comm; set ROWTAIL_ENV if the branch names it differently), with the aiter
# overlay src/aiter-qr-rs-ag, after D1 passed. 136K and 400K traces + real-AL GSM8K 400. From the login node (~1 h):
#   RUNNER=<role> IP=<ip> TREE=<detached worktree of the wiring branch> bash notes/tp8dcp8/validate/d5_rowtail_comm.sh
# Pass: row-tail collectives <= 75 ms per 8K step (trace_breakdown.py) and GSM8K >= 0.98.
set -eo pipefail
[ -n "$TREE" ] || { echo "d5: TREE (the group C wiring tree) is required; it does not exist yet (plan group C)"; exit 2; }
export SERVER_ENV="${ROWTAIL_ENV:-ATOM_K3_ROW_TAIL_COMM=fly} ${SERVER_ENV:-}" \
  AITER_OVERLAYS=${AITER_OVERLAYS:-/shared_nfs/rbrugaro/infx_k31_atom/src/aiter-qr-rs-ag} \
  PHASES=${PHASES:-"warm profile@PROF_CTX=136000 long@LONG_CTX=409600"} GSM8K_N=${GSM8K_N:-400} GSM8K_MIN=${GSM8K_MIN:-0.98}
exec bash /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/solo_prefill.sh ${LABEL:-k31-tp8-d5-rowtail-comm}
