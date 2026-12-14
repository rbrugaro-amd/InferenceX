D="docker exec infx-prefill0"
$D bash -c 'python3 -c "import lmcache,os;print(os.path.dirname(lmcache.__file__))"; pip show lmcache 2>/dev/null | head -3'
for p in 375 726 1040 1298 1618 1940 2268 2520; do
  echo "=== pid $p $($D cat /proc/$p/comm)"
  $D grep -E "Cpus_allowed_list|Mems_allowed_list|VmRSS|VmPin|VmLck" /proc/$p/status
  $D bash -c "cat /proc/$p/numa_maps | awk '{for(i=1;i<=NF;i++) if(\$i ~ /^N[0-9]+=/){split(\$i,a,\"=\"); s[a[1]]+=a[2]}} END{for(k in s) printf \"%s=%.1fGB \", k, s[k]*4096/1e9; print \"\"}'"
  $D bash -c "grep -c . /proc/$p/numa_maps; awk '\$2 ~ /bind|prefer|interleave/' /proc/$p/numa_maps | head -3; awk '{print \$2}' /proc/$p/numa_maps | sort | uniq -c"
done
numastat -m | head -30
