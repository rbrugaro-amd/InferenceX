#!/bin/bash
# stall_hook.sh <run_dir> [stall_s=60]: runs on the PREFILL node's runner (host). Polls prefill0/server.log; when no
# [STEP-PROF] line for stall_s seconds while the server is up, dumps once into <run_dir>/prefill0/stall_dump/:
# py-spy --native of every python process in the prefill container, rocgdb (agents/queues/dispatches + short bt) of
# every ModelRunner process, amd-smi ECC/xgmi, host dmesg tail. Exits after one dump or when the container is gone.
W=/shared_nfs/rbrugaro/infx_k31_atom; R=$1; S=${2:-60}; L=$R/prefill0/server.log; O=$R/prefill0/stall_dump
for i in $(seq 1 80); do C=$(docker ps --format '{{.Names}}' | grep -m1 prefill0); [ -n "$C" ] && break; sleep 15; done
[ -n "$C" ] || { echo "no prefill0 container after 20 min"; exit 1; }
echo "$(date -u +%T) stall_hook on $(hostname) container=$C run=$R stall_s=$S"
until grep -aq STEP-PROF $L 2>/dev/null; do sleep 15; docker ps --format '{{.Names}}' | grep -q prefill0 || exit 0; done
while docker ps --format '{{.Names}}' | grep -q prefill0; do
  last=$(grep -a "STEP-PROF" $L | tail -1 | sed -nE 's/^\[atom ([0-9:]+)\].*/\1/p')
  now=$(date -u +%s); lt=$(date -u -d "$(date -u +%F) $last" +%s 2>/dev/null || echo $now)
  age=$((now - lt)); [ $age -lt -3600 ] && age=$((age + 86400))
  eng=$(grep -a "Engine 000" $L | tail -1); busy=$(echo "$eng" | sed -nE 's/.*Running: ([0-9]+) reqs, Waiting: ([0-9]+) reqs.*/\1 \2/p' | awk '{print ($1+$2>0)}')
  if [ $age -ge $S ] && [ "$busy" = 1 ]; then
    mkdir -p $O; echo "$(date -u +%T) STALL: last STEP-PROF $last (${age}s ago); dumping to $O"
    tail -60 $L > $O/server_tail.txt
    docker exec $C ps -eo pid,ppid,stat,etime,comm,args > $O/ps.txt 2>&1
    RANKS=$(docker exec $C ps -eo pid,comm | awk '$2 ~ /^ATOM::/ {print $1}')
    for p in 1 $RANKS; do
      timeout 60 docker exec $C $W/ext/pyspy/bin/py-spy dump --native --pid $p > $O/pyspy_$p.txt 2>&1
    done
    for p in $RANKS; do
      timeout 120 docker exec $C rocgdb -p $p -batch -ex 'info agents' -ex 'info queues' -ex 'info dispatches' \
        -ex 'thread apply all bt 8' > $O/rocgdb_$p.txt 2>&1
    done
    timeout 60 amd-smi metric --ecc > $O/amdsmi_ecc.txt 2>&1; timeout 60 amd-smi xgmi --metric > $O/amdsmi_xgmi.txt 2>&1
    dmesg -T 2>&1 | tail -200 > $O/dmesg_tail.txt
    echo "$(date -u +%T) dump done: $(ls $O | wc -l) files"; exit 0
  fi
  sleep 15
done
