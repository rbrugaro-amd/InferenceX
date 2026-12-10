cd /shared_nfs/rbrugaro/infx_k31_atom
for r in 0 4; do echo "######## 122616 rank $r"; python3 -I notes/pdfinish/probe/host_ops.py $(ls runs/20261210T1201Z_k31-pdfinish-prof-1h/prefill0/torch_prof/rank_$r/*.trace.json.gz | sed -n 3p) 5; done
for r in 0 6; do echo "######## 122613 rank $r"; python3 -I notes/pdfinish/probe/host_ops.py $(ls runs/20261210T1201Z_k31-pdfinish-prof-1h/prefill0/torch_prof/rank_$r/*.trace.json.gz | sed -n 2p) 5; done
