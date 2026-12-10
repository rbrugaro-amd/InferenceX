#!/bin/bash
# Round 2 (saturated load + profiled probe): prof arm (base tree + torch profiler: probe, short at C32, long at C12), then
# the defer arm with the same short/long load.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
BENCH_ENV="PHASES='warm probe short long' PYSPY=0 PROFILE_EP=10.245.148.78:8010 SHORT_CONC=32 SHORT_S=180 LONG_CONC=12 LONG_S=300" \
  bash driver/pdfinish/run_ab.sh prof
echo "$(date -u +%FT%TZ) round2: holding the nodes for the defer arm" > runs/PD_OVERHEAD_LOCK
BENCH_ENV="PHASES='warm short long' SHORT_CONC=32 SHORT_S=180 LONG_CONC=12 LONG_S=300" \
  bash driver/pdfinish/run_ab.sh defer
