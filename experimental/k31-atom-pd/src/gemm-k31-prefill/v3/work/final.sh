# final.sh: select the 16384 bucket -> candidate = v2 rows + new -> paired validation -> prune -> v3 CSV
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/v3/work/common.sh; date -u
PY="docker run --rm --name infx-g9-py -v $P:$P --entrypoint python3 $IMG"
$PY $W/select.py $W/sel_new.csv 16384 > $W/select.txt 2>&1; cat $W/select.txt
$PY -c "import pandas as pd; a=pd.read_csv('$P/v2/$F'); b=pd.read_csv('$W/sel_new.csv'); c=pd.concat([a,b[a.columns]]).sort_values(['N','K','M']); assert not c.duplicated(['gfx','cu_num','M','N','K','q_dtype_w']).any(); c.to_csv('$W/cand_v3.csv',index=False); print(len(c),'rows')"
VMS=190,3244,8139,8300,9500,11000,12000,13777,15000,16200,16300,16384 bash $W/val.sh $W/cand_v3.csv v3
$PY $W/prune.py $W/cand_v3.csv v3 $V/$F > $W/prune.txt 2>&1; cat $W/prune.txt
docker ps -a --format '{{.Names}}' | grep infx-g9 || echo "no infx-g9 containers"; date -u
