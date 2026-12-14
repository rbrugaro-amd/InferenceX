#!/bin/bash
# Fires one 20 s torch-profiler window on decode0 (190:8020) 15 min into R11-2N's measured hour.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
until R=$(ls -td runs/*_k31-tp8dcp8-1p1d-c32-r11-1h 2>/dev/null | head -1) && [ -n "$R" ] && grep -q "Credit phase start: profiling" $R/client.log 2>/dev/null; do sleep 30; done
echo "$(date -u +%T) measured hour started in $R"; sleep 900
echo "$(date -u +%T) start_profile: $(curl -s -m 60 -X POST http://10.245.154.214:8020/start_profile | head -c 200)"
sleep 20
echo "$(date -u +%T) stop_profile: $(curl -s -m 300 -X POST http://10.245.154.214:8020/stop_profile | head -c 300)"
