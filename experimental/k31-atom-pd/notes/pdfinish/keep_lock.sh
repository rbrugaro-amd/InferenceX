#!/bin/bash
# Keeps runs/PD_OVERHEAD_LOCK present (run_ab.sh removes it at its end) until notes/pdfinish/RELEASE exists.
L=/shared_nfs/rbrugaro/infx_k31_atom/runs/PD_OVERHEAD_LOCK; R=/shared_nfs/rbrugaro/infx_k31_atom/notes/pdfinish/RELEASE
while [ ! -f $R ]; do [ -f $L ] || echo "$(date -u +%FT%TZ) PD finishing-step session (pd-finish agent) holds s0+s1" > $L; sleep 3; done
rm -f $L $R
