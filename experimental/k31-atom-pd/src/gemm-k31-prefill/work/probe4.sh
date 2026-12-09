IMG=sha256:b25115cc3d0ff34dc9d5736e247ef244cabb99e253457da803339b8fa02311d6
W=/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work
docker run --rm --name infx-g9-probe4 -v $W:$W -w /app/aiter-test --device /dev/kfd --device /dev/dri --group-add video -e HIP_VISIBLE_DEVICES=0 --entrypoint bash $IMG -c "
grep -rn 'getPaddedM' csrc/include csrc/cpp_itfs csrc/kernels 2>/dev/null | head -5
f=\$(grep -rln 'int getPaddedM\|getPaddedM(int' csrc | head -1); echo FILE \$f; grep -n 'getPaddedM' -A40 \$f | head -60
python3 csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py --help 2>&1 | tail -90
python3 -c '
from aiter.ops.gemm_op_common import get_padded_m
for M in [1,7,100,300,511,513,1000,2000,4000,5000,7000,8084,8100,8184,8192]:
  print(M, [get_padded_m(M,49408,7168,g) for g in (0,1)], [get_padded_m(M,7168,6144,g) for g in (0,1)])
'
"
