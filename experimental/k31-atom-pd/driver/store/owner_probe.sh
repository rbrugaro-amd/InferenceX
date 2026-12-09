#!/bin/bash
# owner_probe.sh <out_dir> <gib> <numa> [evict]: on a node with no Store running. Starts one master + 4 owners
# (ionic_4..7, or ionic_0..3 for numa 0) bound to <numa> with <gib> GiB each, reports which mount, then removes them.
# evict=1 first drops this node's page cache of the model and image tars (posix_fadvise DONTNEED; no root needed).
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
OUT=$1; GIB=$2; NUMA=$3; EVICT=${4:-0}; mkdir -p $OUT
IMG=rocm/atom-dev:nightly_202612071510; IP=$(ip -4 -br addr show $NIC | awk '{print $3}' | cut -d/ -f1)
NUMA_EXEC=/app/ATOM/.github/scripts/atomesh/numa_exec.py
snap() { echo "== $1"; numactl -H | grep -E "free"; grep -E "^(MemFree|Cached|Mlocked)" /proc/meminfo; }
{ snap before
if [ "$EVICT" = compact ]; then
  # Host-wide on our exclusive allocation: drop clean page cache and compact memory so THP-backed owner buffers get
  # huge pages (the ionic MR registration fails with ENOMEM on fragmented 4K-page buffers, hypothesis).
  docker run --rm --privileged --entrypoint bash $IMG -c "sync; echo 3 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory; grep -E 'thp|compact' /proc/vmstat | grep -E 'thp_fault_alloc|thp_fault_fallback |compact_success|compact_fail'"
  snap after-compact
fi
if [ "$EVICT" = 1 ]; then
  python3 - <<'PY'
import os, glob
n = 0
for f in glob.glob("/shared_nfs/huggingface_models/Kimi-K3.1-Pro/*.safetensors") + glob.glob("/shared_nfs/rbrugaro/n7_images/*.tar"):
    fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd); n += 1
print("fadvise DONTNEED on", n, "files")
PY
  snap after-evict
fi
COMMON="--network host --ipc host --cap-add SYS_NICE --cap-add IPC_LOCK --security-opt seccomp=unconfined --device /dev/infiniband --ulimit memlock=-1 $IONIC_FIX"
NICS=${NICS:-$([ $NUMA = 1 ] && echo "4 5 6 7" || echo "0 1 2 3")}
docker run -d --name infx-probe-master $COMMON -e MC_GID_INDEX=1 --entrypoint bash $IMG -c "$(for i in $NICS; do printf 'python3 %s %s mooncake_master --rpc_port=%d --enable_http_metadata_server=true --http_metadata_server_host=0.0.0.0 --http_metadata_server_port=%d --metrics_port=%d & ' $NUMA_EXEC $NUMA $((27051+100*i)) $((27080+100*i)) $((27090+100*i)); done) wait" > /dev/null
sleep 8
for i in $NICS; do
  docker run -d --name infx-probe-owner$i $COMMON -e MC_GID_INDEX=1 -e MC_NUM_QP_PER_EP=1 -e GLIBC_TUNABLES=glibc.malloc.hugetlb=1 -e MC_MAX_MR_SIZE=${MR_SIZE:-68719476736} -e MC_TCP_BIND_ADDRESS=$IP \
    -v $OUT:/logs --entrypoint bash $IMG -c "ulimit -l unlimited; exec python3 $NUMA_EXEC $NUMA mooncake_client --host=$IP --port=$((27052+i)) --master_server_address=$IP:$((27051+100*i)) --metadata_server=http://$IP:$((27080+100*i))/metadata --protocol=rdma --device_names=ionic_$i --global_segment_size=$((GIB*1024*1024*1024)) --local_buffer_size=0 --threads=4 > /logs/owner-ionic_$i.log 2>&1" > /dev/null
done
sleep 150
for i in $NICS; do echo "ionic_$i: $(grep -cE 'Failed to register' $OUT/owner-ionic_$i.log) register failures; $(grep -oE 'Failed to setup client.*|Successfully mounted.*|Mount segment success.*' $OUT/owner-ionic_$i.log | head -1)"; done
snap with-owners
docker ps -a --format '{{.Names}}' | grep '^infx-probe-' | xargs -r docker rm -f > /dev/null
snap after-cleanup; } > $OUT/probe.txt 2>&1
cat $OUT/probe.txt
