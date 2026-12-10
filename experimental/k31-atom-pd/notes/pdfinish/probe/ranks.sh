cd /shared_nfs/rbrugaro/infx_k31_atom
for b in 122616 122613; do for r in 1 2 3 4 5 6 7; do
  f=$(ls runs/20261210T1201Z_k31-pdfinish-prof-1h/prefill0/torch_prof/rank_$r/*_${b}_*.trace.json.gz 2>/dev/null | head -1); [ -n "$f" ] || f=$(ls runs/20261210T1201Z_k31-pdfinish-prof-1h/prefill0/torch_prof/rank_$r/*.trace.json.gz | sed -n "$([ $b = 122613 ] && echo 2 || echo 3)p")
  python3 -I driver/ppbench/trace_breakdown.py $f notes/pdfinish/probe/${b}_rank$r.json > /dev/null 2>&1 &
done; wait; done
for r in 1 2 3 4 5 6 7; do python3 -I driver/ppbench/trace_comm_ctx.py $(ls runs/20261210T1201Z_k31-pdfinish-prof-1h/prefill0/torch_prof/rank_$r/*.trace.json.gz | sed -n 3p) "qr_all_reduce" 2>&1 | head -3 | sed "s/^/r$r /"; done
