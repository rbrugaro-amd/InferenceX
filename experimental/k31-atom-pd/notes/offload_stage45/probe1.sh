set -x
hostname
date -u
lscpu | head -40
numactl -H
rocm-smi --showtopo 2>&1 | head -80
for c in /sys/class/drm/card*/device; do echo "$c numa=$(cat $c/numa_node 2>/dev/null) bdf=$(basename $(readlink -f $c)) cpus=$(cat $c/local_cpulist 2>/dev/null)"; done
cat /sys/class/kfd/kfd/topology/nodes/*/properties 2>/dev/null | grep -E "^(cpu_cores_count|simd_count|location_id|domain|unique_id|gfx_target_version)" | paste - - - - - - | head -20
for n in /sys/class/kfd/kfd/topology/nodes/*; do echo "$n $(grep -E 'location_id|simd_count' $n/properties | tr '\n' ' ') io_links: $(cat $n/io_links/*/properties 2>/dev/null | grep -E 'node_to|numa|weight' | tr '\n' ' ' | head -c 400)"; done
docker ps --format '{{.Names}} {{.Status}}'
docker exec infx-prefill0 bash -c 'env | grep -E "LMCACHE|HSA_|ATOM_OFFLOAD|OFFLOAD_|NUMA|OMP|HIP_VISIBLE|ROCR|CUDA_VISIBLE" | sort'
docker exec infx-prefill0 bash -c 'ps -eo pid,ppid,nlwp,psr,pcpu,rss,comm,args --sort=pid | head -60'
