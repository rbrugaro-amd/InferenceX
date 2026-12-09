#!/bin/bash
# verify_node.sh <out_dir>: sha256 every Kimi-K3.1-Pro shard (+ the DSpark drafter) as THIS node reads them, compare with
# the Hugging Face hashes; evict and re-read any mismatching file once (a stale page cache served corrupt weights on 235).
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
OUT=$1/$(hostname); mkdir -p $(dirname $OUT)
M=/shared_nfs/huggingface_models/Kimi-K3.1-Pro; DS=/shared_nfs/huggingface_models/Kimi-K3.1-Pro-DSpark/model.safetensors
DS_SHA=83a4f35d3a68fe69275b548a0658f687b5bddaf48f8201f999ef81b538f1fb5f
check() { (cd $M && ls *.safetensors | xargs -P 24 -n 1 sha256sum; sha256sum $DS) > $OUT.sha
  : > $OUT.bad; while read -r h f; do
    if [ "$f" = "$DS" ]; then want=$DS_SHA; else want=$(sed -n 2p $M/.cache/huggingface/download/$f.metadata); f=$M/$f; fi
    [ "$h" = "$want" ] || echo $f >> $OUT.bad; done < $OUT.sha; }
check; n1=$(wc -l < $OUT.bad)
if [ $n1 -gt 0 ]; then
  python3 -c "
import os,sys
for f in open(sys.argv[1]).read().split():
    fd=os.open(f,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)" $OUT.bad
  cp $OUT.bad $OUT.bad.first; check
fi
echo "$(hostname): 97 files, first pass $n1 bad, final $(wc -l < $OUT.bad) bad" | tee $OUT.summary
