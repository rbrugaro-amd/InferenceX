#!/bin/bash
# verify_model.sh <model_dir> <out> [evict_list|all|none]: on a node. Optionally evicts this node's page cache of the
# listed shards (posix_fadvise DONTNEED; NFS re-reads them on next access), then sha256s every *.safetensors in
# parallel and compares with the HF download metadata (.cache/huggingface/download/<f>.metadata, line 2 = sha256).
M=$1; OUT=$2; EV=${3:-none}
cd $M || exit 2
if [ "$EV" != none ]; then
  [ "$EV" = all ] && LIST=$(ls *.safetensors) || LIST=$(cat $EV)
  python3 - $LIST <<'PY'
import os, sys
for f in sys.argv[1:]:
    fd = os.open(f, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
print("evicted", len(sys.argv) - 1)
PY
fi
ls *.safetensors | xargs -P 24 -n 1 sha256sum > $OUT.sha 2>&1
bad=0; while read -r h f; do want=$(sed -n 2p .cache/huggingface/download/$f.metadata 2>/dev/null)
  [ "$h" = "$want" ] || { echo "MISMATCH $f got $h want $want"; bad=$((bad+1)); }; done < $OUT.sha
echo "$(hostname) $M: $(wc -l < $OUT.sha) shards, $bad mismatches" | tee $OUT.summary
