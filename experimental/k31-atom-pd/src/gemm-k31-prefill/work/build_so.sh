# build_so.sh CSV OUTDIR: rebuild the production a8w8 bpreshuffle CK + CK-tile modules from the image's merged tables plus CSV
# (mounted into model_configs/ under the name it will have at runtime), in a throwaway container; copy the two .so to OUTDIR.
source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/work/common.sh
CSV=$1; OUT=$2; mkdir -p $OUT
docker run --rm --name infx-g9-build $GPU -v $P:$P -v $CSV:$MC/$F:ro --entrypoint bash $IMG -c "cd /app/aiter-test && md5sum $J/module_gemm_a8w8_bpreshuffle.so $J/module_gemm_a8w8_bpreshuffle_cktile.so && \
  python3 $W/prebuild.py module_gemm_a8w8_bpreshuffle module_gemm_a8w8_bpreshuffle_cktile && \
  cp $J/module_gemm_a8w8_bpreshuffle.so $J/module_gemm_a8w8_bpreshuffle_cktile.so $OUT/ && chmod a+r $OUT/*.so && md5sum $OUT/*.so && wc -l /tmp/aiter_configs/a8w8_bpreshuffle_tuned_gemm.csv"
