#!/bin/bash
until grep -q "^EXIT" /shared_nfs/rbrugaro/infx_k31_atom/runner/logs/dB-prep-085.log; do sleep 20; done
grep -q "^EXIT 0" /shared_nfs/rbrugaro/infx_k31_atom/runner/logs/dB-prep-085.log || { echo "prep failed"; exit 2; }
grep -q "final 0 bad" /shared_nfs/rbrugaro/infx_k31_atom/runs/20261208T1625Z_prep-4nodes/crsuse2-m2m-v3-085.summary || { echo "weights bad"; exit 3; }
cd /shared_nfs/rbrugaro/infx_k31_atom && export STAGGER_S=30 SYNTHETIC_AL=golden CONFIG_KEY=kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg SRT_RECIPE=override_2p1d_dp16_c48 IMAGE_PROFILE=endpoints-dspark LOCAL_OVERRIDE=/shared_nfs/rbrugaro/infx_k31_atom/overrides/endpoints-1p8bal-g9-1d16-dspark-c64-1h.yaml PREFILL="p0:10.245.152.99" DECODE="dA:10.245.150.155 dB:10.245.158.111" PREWARM=1 GSM8K_N=400 GSM8K_MIN=0.95 PREFILL_GATE=1 CLIENT=1 PREFILL_GEMM=/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill
out=$(bash driver/launch.sh k31-1p8bal-g9-1d16-dspark-c64-1h 2>&1); echo "$out"; R=$(echo "$out" | grep launched | awk '{print $2}')
echo "bash /shared_nfs/rbrugaro/infx_k31_atom/driver/snapshot_loop.sh $R 900" | runner/q dA snapshot-$(basename $R)
