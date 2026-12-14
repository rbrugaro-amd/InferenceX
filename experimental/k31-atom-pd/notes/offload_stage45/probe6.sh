for c in /sys/class/drm/card*/device; do [ -f $c/mem_info_gtt_used ] && echo "$(basename $(readlink -f $c)) numa=$(cat $c/numa_node) gtt_total=$(cat $c/mem_info_gtt_total) gtt_used=$(cat $c/mem_info_gtt_used)"; done
cat /proc/sys/kernel/numa_balancing
