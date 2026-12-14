#!/bin/bash
# analyze.sh <arm>...: reprof_breakdown.py on each r5 A/B arm's 136K trace (rank 0, first trace file = the 136K prompt) into
# <run>/analysis/136k_rank0.json, then one reprof_table.py table (short = steps 0-1, ~115K = steps 12-15, steady).
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
cols=()
for arm in "$@"; do
  R=$(ls -td runs/*_k31-tp8-prefill-r5-$arm | head -1); mkdir -p $R/analysis
  T=$(ls $R/solo0/torch_prof/rank_0/*.json.gz | head -1)
  [ -s $R/analysis/136k_rank0.json ] || python3 notes/tp8dcp8/reprofile/reprof_breakdown.py $T $R/analysis/136k_rank0.json > $R/analysis/136k_rank0.txt 2>&1
  [ -s $R/analysis/136k_rank0_step13_kernels.txt ] || python3 notes/tp8dcp8/reprofile/step_kernels.py $T 13 > $R/analysis/136k_rank0_step13_kernels.txt 2>&1
  cols+=("$arm short=$R/analysis/136k_rank0.json@0,1" "$arm 115K=$R/analysis/136k_rank0.json@12-15" "$arm steady=$R/analysis/136k_rank0.json@steady")
done
python3 notes/tp8dcp8/reprofile/reprof_table.py "${cols[@]}"
