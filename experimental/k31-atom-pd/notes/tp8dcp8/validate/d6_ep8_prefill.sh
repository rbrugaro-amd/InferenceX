#!/bin/bash
# D6 (plan item #14, profile P4): solo prefill with --enable-expert-parallel under TP attention (112 experts a rank,
# all-reduce instead of the row tail), GSM8K 100, then warm-up and a 136K trace. Config only, r2 prefill tree.
# From the login node (~1.5 h incl. JIT; the a4w4 E=112 tuning is separate):
#   RUNNER=<role> IP=<ip> bash notes/tp8dcp8/validate/d6_ep8_prefill.sh
# Pass: it serves and GSM8K >= 0.95; then compare the MoE share of the 8K step with the TP8 trace (untuned E=112 rows).
set -eo pipefail
export SERVER_ARGS="--enable-expert-parallel= ${SERVER_ARGS:-}" PHASES=${PHASES:-"warm profile@PROF_CTX=136000"} \
  GSM8K_N=${GSM8K_N:-100} GSM8K_MIN=${GSM8K_MIN:-0.95}
exec bash /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/solo_prefill.sh ${LABEL:-k31-tp8-d6-ep8-prefill}
