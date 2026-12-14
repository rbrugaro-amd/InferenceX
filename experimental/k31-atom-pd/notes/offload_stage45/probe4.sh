docker exec infx-prefill0 bash -c 'env | grep -E "GPU_MAX_HW_QUEUES|HIP_|AMD_|HSA_|ROC|TORCH_NCCL|NCCL|RCCL|OMP_NUM|MKL" | sort'
ls /sys/class/kfd/kfd/proc/ | head -50
for p in $(ls /sys/class/kfd/kfd/proc/); do
  c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-40); comm=$(cat /proc/$p/comm 2>/dev/null)
  echo "== hostpid $p comm=$comm cmd=$c"
  for q in /sys/class/kfd/kfd/proc/$p/queues/*; do [ -d $q ] && echo "q$(basename $q) gpuid=$(cat $q/gpuid 2>/dev/null) type=$(cat $q/type 2>/dev/null) size=$(cat $q/size 2>/dev/null)"; done | sort | uniq -c | head -40
done
for g in /sys/class/kfd/kfd/topology/nodes/*; do echo "$g gpu_id=$(cat $g/gpu_id) $(grep location_id $g/properties)"; done
