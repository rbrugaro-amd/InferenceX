cd /shared_nfs/rbrugaro/infx_k31_atom
for f in runs/20261210T1201Z_k31-pdfinish-prof-1h/prefill0/torch_prof/rank_0/*.trace.json.gz; do
  b=$(basename $f .pt.trace.json.gz)
  python3 -I driver/ppbench/trace_breakdown.py $f notes/pdfinish/probe/${b}_rank0.json > notes/pdfinish/probe/${b}_rank0.log 2>&1
done
ls notes/pdfinish/probe
