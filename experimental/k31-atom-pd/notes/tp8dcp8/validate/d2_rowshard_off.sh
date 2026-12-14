#!/bin/bash
# D2 (plan item #7): solo prefill ("solo-graphs" server, r2 prefill tree) with the K3 row-sharded MoE tail off
# (ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD=1000000: all-reduce via INT4 quick-reduce + dual-stream shared experts),
# real-AL GSM8K 400, then warm-up and one 136K torch-profiler trace. From the login node (~1 h, 1 node):
#   RUNNER=<role> IP=<node ip> bash notes/tp8dcp8/validate/d2_rowshard_off.sh
# Pass: GSM8K >= 0.98 (baseline 0.9925) and the 8K-step time -5% vs runs/20261210T0420Z_k31-tp8dcp8-solo-graphs-profile
# (driver/ppbench/trace_breakdown.py on solo0/torch_prof). If it passes, R2 may use overrides/...-c64-r2-norowshard.yaml.
set -eo pipefail
export SERVER_ENV="ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD=1000000 ${SERVER_ENV:-}" PHASES=${PHASES:-"warm profile"} \
  PROF_CTX=${PROF_CTX:-136000} GSM8K_N=${GSM8K_N:-400} GSM8K_MIN=${GSM8K_MIN:-0.98}
exec bash /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/solo_prefill.sh ${LABEL:-k31-tp8-d2-norowshard}
