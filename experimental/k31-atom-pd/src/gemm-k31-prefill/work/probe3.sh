IMG=sha256:b25115cc3d0ff34dc9d5736e247ef244cabb99e253457da803339b8fa02311d6
W=/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work
docker run --rm --name infx-g9-probe3 -v $W:$W -w /app/aiter-test --entrypoint bash $IMG -c "
cp aiter/ops/gemm_op_common.py $W/gemm_op_common.py
cp csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py $W/tune_script.py
ls csrc/ck_gemm_a8w8_bpreshuffle/ csrc/cktile_gemm_a8w8_bpreshuffle/
md5sum aiter/jit/module_gemm_a8w8_bpreshuffle.so aiter/jit/module_gemm_a8w8_bpreshuffle_cktile.so aiter/configs/model_configs/*a8w8_bpreshuffle_tuned_gemm*.csv aiter/configs/a8w8_bpreshuffle_tuned_gemm.csv
ls aiter/jit/ | grep -i tune
python3 csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py --help 2>&1 | tail -80
du -sh aiter/jit/flydsl_cache; ls aiter/jit/flydsl_cache | wc -l
"
docker run --rm --entrypoint bash k3pd-atom-radixark:main-ar -c "cd /app/aiter-test; md5sum aiter/jit/module_gemm_a8w8_bpreshuffle.so aiter/jit/module_gemm_a8w8_bpreshuffle_cktile.so aiter/configs/model_configs/*a8w8_bpreshuffle_tuned_gemm*.csv aiter/configs/a8w8_bpreshuffle_tuned_gemm.csv"
