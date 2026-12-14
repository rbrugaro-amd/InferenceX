#!/bin/bash
# analyze_trace.sh <trace.pt.trace.json.gz> <atom|vllm> <B> <out_prefix>: on a node (streaming, stdlib).
# extract.py -> <out_prefix>.pkl; step_split.py -> _ss.json (ATOM's main stream auto-detected: the stream that carries
# the decode[...] annotations, 10 with #2604); kname.py / kcount.py at B -> _kname_b<B>.txt / _kcount_b<B>.txt;
# layer_seq.py -> _seq_b<B>.md.
set -eo pipefail
T=$1; KIND=$2; B=$3; O=$4
P=/shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8; G=/shared_nfs/rbrugaro/infx_k31_atom_v2/notes/decode_gap
[ -s $O.pkl ] || nice python3 -I $P/pdgap/extract.py $T $O.pkl
if [ $KIND = atom ]; then
  export STEP_MAIN_STREAM=$(python3 -I -c "
import pickle,collections,sys
d=pickle.load(open('$O.pkl','rb'))
c=collections.Counter(x[4] for x in d['gua'] if x[2].startswith('decode['))
print(c.most_common(1)[0][0] if c else 3)")
  echo "main stream $STEP_MAIN_STREAM"
fi
nice python3 -I $P/tracecmp/step_split.py $O.pkl $KIND ${O}_ss.json > ${O}_ss.log 2>&1 || tail -5 ${O}_ss.log
nice python3 -I $G/kname.py $O.pkl $KIND $B > ${O}_kname_b$B.txt 2>&1 || true
nice python3 -I $G/kcount.py $O.pkl $KIND $B > ${O}_kcount_b$B.txt 2>&1 || true
nice python3 -I $G/layer_seq.py $O.pkl $KIND $B ${O}_seq_b$B.md > ${O}_seq.log 2>&1 || true
nice python3 -I $P/tracecmp/cmp_split.py X=${O}_ss.json@$B > ${O}_split_b$B.md 2>&1 || true
nice python3 -I $P/tracecmp/cmp_split.py X=${O}_ss.json@$B:normal > ${O}_split_b${B}_normal.md 2>&1 || true
cat ${O}_ss.log | head -30
