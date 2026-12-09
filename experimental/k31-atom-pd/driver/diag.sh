#!/bin/bash
# diag.sh <run_dir> <node> <container>: host-memory samples every 30 s into <run_dir>/<node>/diag/, and py-spy dumps of
# every Python process in <container> (3 dumps, 30 s apart) the first time the server log shows a stall:
# two consecutive engine stat lines with Waiting > 10 and prompt throughput < 500 tok/s.
set -eo pipefail
RUN_DIR=$1; NODE=$2; CTR=$3
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
source $INFX_REPO/benchmarks/check_env.sh
check_env_vars RUN_DIR NODE CTR
D=$RUN_DIR/$NODE/diag; L=$RUN_DIR/$NODE/server.log; mkdir -p $D
docker exec $CTR sh -c "[ -x /scratch/pyspy/bin/py-spy ] || pip install -q --target /scratch/pyspy py-spy" > $D/pyspy_install.log 2>&1 || true

dump() {
  local tag=$1
  docker exec $CTR sh -c 'for p in $(pgrep -f python3); do echo "=== pid $p: $(tr "\0" " " < /proc/$p/cmdline | cut -c1-160)"; /scratch/pyspy/bin/py-spy dump --pid $p 2>&1; done' > $D/pyspy_$tag.txt 2>&1 || true
}

dumped=0
while docker ps --format '{{.Names}}' | grep -qx $CTR; do
  t=$(date -u +%FT%TZ)
  { echo "## $t"; grep -E "^(MemTotal|MemFree|MemAvailable|Cached|Buffers|AnonPages|AnonHugePages|Shmem|Mlocked|Unevictable|Dirty|Writeback|PageTables|Committed_AS):" /proc/meminfo; } >> $D/meminfo.log
  { echo "## $t"; grep -E "^(compact_|pgscan|pgsteal|thp_|numa_|pgmigrate|kswapd|allocstall|pgmajfault)" /proc/vmstat; } >> $D/vmstat.log
  { echo "## $t"; numastat -m 2>/dev/null | grep -E "MemFree|FilePages|AnonPages|AnonHugePages|Mlocked|Unevictable|Shmem" || true; } >> $D/numastat.log
  if [ $dumped = 0 ] && grep -aq "Engine 000" $L 2>/dev/null; then
    slow=$(grep -a "Engine 000" $L | tail -2 | awk '{for(i=1;i<=NF;i++){if($i=="throughput:"&&$(i-1)=="prompt")t=$(i+1); if($i=="Waiting:")w=$(i+1)} if(t+0<500 && w+0>10) n++} END{print n+0}')
    if [ "$slow" = 2 ]; then
      echo "$t stall detected" >> $D/events.log
      for k in 1 2 3; do dump "${k}_$(date -u +%H%M%S)"; sleep 30; done
      dumped=1
    fi
  fi
  sleep 30
done
