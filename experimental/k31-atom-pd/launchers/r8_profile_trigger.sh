#!/bin/bash
# Fires one 20 s torch-profiler window on decode0 (165:8020) 25 min into R8's measured hour.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
until R=$(ls -td runs/*_k31-tp8dcp8-c64-r8-1h 2>/dev/null | head -1) && [ -n "$R" ] && grep -q "Credit phase start: profiling" $R/client.log 2>/dev/null; do sleep 30; done
echo "$(date -u +%T) measured hour started in $R"; sleep 1500
echo "$(date -u +%T) start_profile: $(curl -s -m 60 -X POST http://10.245.148.78:8020/start_profile | head -c 200)"
sleep 20
echo "$(date -u +%T) stop_profile: $(curl -s -m 300 -X POST http://10.245.148.78:8020/stop_profile | head -c 300)"
