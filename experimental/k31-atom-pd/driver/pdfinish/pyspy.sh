#!/bin/bash
# pyspy.sh <container> <out_dir> [mode] [n|seconds]: py-spy on the EngineCore and TP0 worker of a running ATOM server
# container (needs --cap-add SYS_PTRACE, which serve.sh sets). The binary is the static py-spy 0.4.4 vendored on NFS
# (ext/pyspy/bin/py-spy, from the PyPI wheel; sha256 a942634c...), so nothing is installed in the image.
#   mode dump   (default): n (default 20) `py-spy dump` snapshots of each process, 0.25 s apart.
#   mode record: `py-spy record --threads --idle --native -r 200 -d <seconds, default 30> --format raw` per process
#                (collapsed stacks; grep/flamegraph them offline).
set -o pipefail
C=$1; OUT=$2; MODE=${3:-dump}; N=${4:-}
PS=/shared_nfs/rbrugaro/infx_k31_atom/ext/pyspy/bin/py-spy
mkdir -p $OUT
pids=$(docker exec $C sh -c 'for p in $(pgrep -f python); do c=$(cat /proc/$p/comm); a=$(tr "\0" " " < /proc/$p/cmdline | cut -c1-80); echo "$p|$c|$a"; done' \
  | grep -E '\|(EngineCore[^|]*|TP0|DP0TP0)\|' | cut -d'|' -f1,2)
[ -n "$pids" ] || { echo "no EngineCore/TP0 process titles in $C; python pids:"; docker exec $C pgrep -af python | cut -c1-150; exit 2; }
echo "$pids" > $OUT/pids.txt
ts=$(date -u +%H%M%S)
for e in $pids; do
  pid=${e%%|*}; name=${e##*|}
  case $MODE in
    dump) for k in $(seq ${N:-20}); do echo "=== $(date -u +%T.%N | cut -c1-12) $name pid $pid"; docker exec $C $PS dump --pid $pid 2>&1; sleep 0.25; done > $OUT/dump_${ts}_$name.txt ;;
    record) docker exec $C $PS record --pid $pid --threads --idle --native -r 200 -d ${N:-30} --format raw -o /logs/pyspy_${ts}_$name.raw > $OUT/record_${ts}_$name.log 2>&1 & ;;
  esac
done
wait
echo "py-spy $MODE done: $OUT ($ts)"
