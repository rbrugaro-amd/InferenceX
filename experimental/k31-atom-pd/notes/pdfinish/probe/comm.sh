cd /shared_nfs/rbrugaro/infx_k31_atom
for b in 122616_584 122613_054 122609_480; do
  f=$(ls runs/20261210T1201Z_k31-pdfinish-prof-1h/prefill0/torch_prof/rank_0/*${b}*.trace.json.gz)
  echo "=== $b allreduce-like"; python3 -I driver/ppbench/trace_comm_ctx.py $f "allreduce|all_reduce|cross_device|twoshot|oneshot|codecq|quick" 2>&1 | head -25
done
