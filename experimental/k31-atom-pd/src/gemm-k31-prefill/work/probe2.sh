IMG=sha256:b25115cc3d0ff34dc9d5736e247ef244cabb99e253457da803339b8fa02311d6
W=/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work
docker run --rm --name infx-g9-probe2 -v $W:$W -w /app/aiter-test --entrypoint bash $IMG -c "
cd /app/aiter-test; git log -1 --format='%H %cd' 2>&1 | head -2; git status --short | head -20
ls aiter/configs/ | grep -i bpreshuffle; ls aiter/configs/model_configs/ | grep -i bpreshuffle
ls csrc/ | grep -i a8w8; ls csrc/gemm_a8w8_bpreshuffle* 2>/dev/null
ls aiter/jit/*.so | grep -i a8w8
python3 - <<'PY'
import inspect, aiter
from aiter.ops import gemm_op_a8w8 as g
src = inspect.getsource(g)
open('$W/gemm_op_a8w8.py','w').write(src)
from aiter.jit import core
open('$W/jit_core.py','w').write(inspect.getsource(core))
from aiter.jit.core import AITER_CONFIGS
print('TF', AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE)
import pandas as pd
d = pd.read_csv(AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE)
print(len(d), list(d.columns))
d.to_csv('$W/image_merged_bpreshuffle.csv', index=False)
for n,k in [(7168,6144),(7168,12288),(49408,7168),(4096,1536),(18432,1536),(12288,7168),(7168,33792),(67584,7168),(24576,512)]:
    s = d[(d.N==n)&(d.K==k)]
    print(n,k,len(s), sorted(s.M.unique())[:40], s.libtype.value_counts().to_dict() if 'libtype' in s else '')
PY
"
