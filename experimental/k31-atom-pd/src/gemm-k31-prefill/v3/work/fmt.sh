source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/v3/work/common.sh
docker run --rm --name infx-g9-fmt -v $P:$P -w /app/aiter-test --entrypoint bash $IMG -c "
for f in aiter/configs/model_configs/a8w8_bpreshuffle_tuned_gemm_kimik3.csv aiter/configs/model_configs/a8w8_bpreshuffle_untuned_gemm_kimik3.csv aiter/configs/model_configs/a8w8_bpreshuffle_tuned_gemm_kimik3tp8.csv; do echo == \$f; head -2 \$f; done
echo == ours; head -2 $V/$F
python3 - <<'PY'
import pandas as pd
img=pd.read_csv('aiter/configs/model_configs/a8w8_bpreshuffle_tuned_gemm_kimik3.csv'); o=pd.read_csv('$V/$F')
print('same columns, same order:', list(img.columns)==list(o.columns), list(o.columns))
print('dtypes ours:', dict(o.dtypes.astype(str)))
o[['M','N','K','q_dtype_w']].to_csv('$V/a8w8_bpreshuffle_untuned_gemm_kimik31prefill.csv', index=False)
PY
chmod a+rw $V/*.csv
"
