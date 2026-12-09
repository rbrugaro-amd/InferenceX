# final.sh: select all buckets -> superset candidate (v1 rows + new) -> paired validation -> prune -> v2 CSV
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/v2/work/common.sh; date -u
PY="docker run --rm --name infx-g9-py -v $P:$P --entrypoint python3 $IMG"
$PY $W/select.py $W/sel_new.csv 4096 2048 1024 512 256 128 64 32 16 > $W/select.txt 2>&1; tail -3 $W/select.txt
$PY -c "import pandas as pd; a=pd.read_csv('$P/$F'); b=pd.read_csv('$W/sel_new.csv'); c=pd.concat([a,b[a.columns]]).sort_values(['N','K','M']); assert not c.duplicated(['gfx','cu_num','M','N','K','q_dtype_w']).any(); c.to_csv('$W/cand_v2.csv',index=False); print(len(c),'rows')"
bash $W/val.sh $W/cand_v2.csv v2
$PY $W/prune.py $W/cand_v2.csv v2 $V/$F > $W/prune.txt 2>&1; cat $W/prune.txt
date -u
