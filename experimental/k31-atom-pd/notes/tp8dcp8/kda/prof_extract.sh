#!/bin/bash
# prof_extract.sh <run_dir>...: on the node (host python), extract each run's B=16 rank-0 profiler trace to
# <run>/analysis/b16_rank0.pkl and write the per-step kernel list (kern_list.py) to <run>/analysis/b16_kern.txt.
W=/shared_nfs/rbrugaro/infx_k31_atom
for R in "$@"; do
  mkdir -p $R/analysis
  f=$(ls -t $R/decode0/torch_prof/rank_0/*.gz | head -1)
  [ -s $R/analysis/b16_rank0.pkl ] || python3 -I $W/notes/tp8dcp8/pdgap/extract.py $f $R/analysis/b16_rank0.pkl
  python3 -I $W/notes/tp8dcp8/vllmcmp/kern_list.py $R/analysis/b16_rank0.pkl atom 16 > $R/analysis/b16_kern.txt 2>&1
  echo "$R: $(head -3 $R/analysis/b16_kern.txt | tr '\n' ' ')"
done
