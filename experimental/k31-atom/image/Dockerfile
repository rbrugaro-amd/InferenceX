# syntax=docker/dockerfile:1.7
ARG BASE_IMAGE

FROM ${BASE_IMAGE} AS mooncake_build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG MOONCAKE_GO_VERSION
ARG MOONCAKE_GO_SHA256
# /app/mooncake in the base is the Mooncake 206d6340 tree without .git; only the TE module and the HIP GEM allocator
# (kvcache-ai/Mooncake#5584) are rebuilt, the rest of the base's mooncake package stays as shipped.
RUN --mount=type=bind,source=image/patches/mooncake,target=/tmp/mc-patch \
    set -eux; \
    curl -fsSL -o /tmp/go.tgz "https://go.dev/dl/go${MOONCAKE_GO_VERSION}.linux-amd64.tar.gz"; \
    echo "${MOONCAKE_GO_SHA256}  /tmp/go.tgz" | sha256sum -c -; \
    tar -C /usr/local -xzf /tmp/go.tgz; rm /tmp/go.tgz; \
    export PATH=/usr/local/go/bin:$PATH GOTOOLCHAIN=local; \
    cp -a /app/mooncake /build-mc; cd /build-mc; \
    git apply -p2 /tmp/mc-patch/*.diff; \
    HSA_PREFIXS=/opt/rocm; \
    for cfg in /opt/rocm/lib/cmake/hsa-runtime64/hsa-runtime64Config.cmake \
               ${ROCM_PATH}/lib/cmake/hsa-runtime64/hsa-runtime64Config.cmake; do \
      if [ -f "$cfg" ]; then HSA_PREFIXS="$(dirname $(dirname $(dirname $cfg))):$HSA_PREFIXS"; fi; done; \
    mkdir build; cd build; \
    cmake .. -DUSE_HIP=ON -DUSE_HIP_DMABUF=ON -DUSE_ETCD=ON -DENABLE_MULTI_PROTOCOL=ON -DWITH_TE=ON -DWITH_STORE=OFF \
          -DWITH_STORE_RUST=OFF -DBUILD_UNIT_TESTS=ON -DBUILD_EXAMPLES=OFF -DCMAKE_PREFIX_PATH="$HSA_PREFIXS" \
          | tee /tmp/mc-cmake.log; \
    grep -q "HIP dmabuf MR registration enabled" /tmp/mc-cmake.log; \
    grep -qx 'ENABLE_MULTI_PROTOCOL:BOOL=ON' CMakeCache.txt; \
    make -j"$(nproc)" engine asio_shared build_hip_gem_allocator hip_gem_pin_test; \
    ./mooncake-transfer-engine/tests/hip_gem_pin_test; \
    mkdir -p /out; \
    cp -v mooncake-integration/engine.cpython-312-x86_64-linux-gnu.so \
          mooncake-transfer-engine/hip-gem-allocator/hip_gem_allocator.so \
          ../mooncake-integration/allocator.py /out/

FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG ATOM_BASE_COMMIT
ARG AITER_BASE_COMMIT
ARG AMD_KERNELS_REPO
ARG AMD_KERNELS_COMMIT
ARG MOONCAKE_REF
ENV INFX_ROOT=/opt/infx
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# The base's source trees are root-owned git repos; git am refuses them otherwise.
RUN git config --system --add safe.directory '*' && mkdir -p ${INFX_ROOT}

# --no-deps keeps pip away from the base's torch, aiter and FlyDSL.
RUN --mount=type=bind,source=image/patches/amd_kernels,target=/tmp/patches \
    set -eux; \
    git clone --filter=blob:none "${AMD_KERNELS_REPO}" /opt/amd-kernels; \
    git -C /opt/amd-kernels checkout --detach "${AMD_KERNELS_COMMIT}"; \
    git -C /opt/amd-kernels -c user.name=infx-build -c user.email=infx-build@localhost am --3way /tmp/patches/*.patch; \
    SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0+g${AMD_KERNELS_COMMIT:0:12}" \
      pip install --no-deps --no-build-isolation /opt/amd-kernels; \
    python3 -c "import amd_kernels.attention.mla_decode_common, amd_kernels.norm.attnres_rmsnorm_common, \
amd_kernels.moe.latent_moe_common, amd_kernels.gemm.bf16_common, \
amd_kernels.norm.allreduce_attnres_rmsnorm_h7168_ranks8.kernel"

COPY --from=mooncake_build /out/ /tmp/mc-overlay/
RUN set -eux; \
    MC=/opt/venv/lib/python3.12/site-packages/mooncake; \
    cp -v /tmp/mc-overlay/* $MC/; rm -rf /tmp/mc-overlay; \
    python3 -c "import mooncake.engine; from mooncake.allocator import HipGemAllocator"

# Patches 0001/0002 change csrc/kernels/quick_reduce_scatter.cu, so that prebuilt JIT module is rebuilt (CPU only).
RUN --mount=type=bind,source=image/patches/aiter,target=/tmp/patches \
    --mount=type=bind,source=image/scripts,target=/tmp/scripts \
    set -eux; cd /app/aiter-test; \
    test "$(git rev-parse HEAD)" = "${AITER_BASE_COMMIT}"; test -z "$(git status --porcelain --untracked-files=no)"; \
    git -c user.name=infx-build -c user.email=infx-build@localhost am --3way /tmp/patches/*.patch; \
    git log --format='%H %s' "${AITER_BASE_COMMIT}"..HEAD > ${INFX_ROOT}/aiter-patches.applied; \
    GPU_ARCHS="${GPU_ARCH_LIST}" python3 /tmp/scripts/aiter_prebuild_module.py module_quick_reduce_scatter; \
    rm -rf /app/aiter-test/aiter/jit/build/module_quick_reduce_scatter/build; \
    python3 -c "from aiter.dist.device_communicators import quick_rs_ag as q; import aiter.ops.quick_reduce_scatter, \
aiter.ops.topk_decode_gate; assert hasattr(q, 'QuickRsAg')"; \
    python3 -c "from aiter.ops.opus.mla_flat import OpusMlaFlatDecode, min_batch, unsupported_reason, supports"

RUN --mount=type=bind,source=image/patches/atom,target=/tmp/patches \
    set -eux; cd /app/ATOM; \
    test "$(git rev-parse HEAD)" = "${ATOM_BASE_COMMIT}"; test -z "$(git status --porcelain --untracked-files=no)"; \
    git -c user.name=infx-build -c user.email=infx-build@localhost am --3way /tmp/patches/*.patch; \
    git log --format='%H %s' "${ATOM_BASE_COMMIT}"..HEAD > ${INFX_ROOT}/atom-patches.applied; \
    python3 -c "import atom; from atom.utils.hip_gem_pool import nic_pinned_pool"

# aiter merges model_configs/ tables into its runtime config at first use. The bf16 prefill row is not installed:
# its hipBLASLt solution index was tuned against ROCm 7.2.4 (BACKLOG.md).
COPY tuned/ ${INFX_ROOT}/tuned/
RUN set -eux; \
    cp -v ${INFX_ROOT}/tuned/prefill/a8w8_bpreshuffle_tuned_gemm_kimik31tp8prefill.csv \
          ${INFX_ROOT}/tuned/decode/a8w8_bpreshuffle_tuned_gemm_kimik31tp8decode.csv \
          ${INFX_ROOT}/tuned/decode/a8w8_bpreshuffle_tuned_gemm_kimik31kdainproj.csv \
          /app/aiter-test/aiter/configs/model_configs/; \
    python3 -c "from aiter.jit.core import AITER_CONFIGS as C; print(C.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE)"; \
    rm -rf /tmp/aiter_configs

# PP8 prefill + DP16/EP16 decode tables. aiter raises on the first lookup when two tables share a shape key, so the
# config import is the build-time duplicate check. hipBLASLt rows are left out: their solution indices are ROCm-build
# specific.
COPY tuned/ep/ ${INFX_ROOT}/tuned-ep/
RUN set -eux; \
    cp -v ${INFX_ROOT}/tuned-ep/prefill/*.csv ${INFX_ROOT}/tuned-ep/decode/*.csv ${INFX_ROOT}/tuned-ep/endpoints/*.csv \
          /app/aiter-test/aiter/configs/model_configs/; \
    python3 -c "from aiter.jit.core import AITER_CONFIGS as C; print(C.AITER_CONFIG_GEMM_A8W8_BPRESHUFFLE_FILE, \
C.AITER_CONFIG_GEMM_BF16_FILE, C.AITER_CONFIG_FMOE_FILE)"; \
    rm -rf /tmp/aiter_configs

RUN --mount=type=bind,source=image/scripts,target=/tmp/scripts \
    set -eux; cd /app/aiter-test; \
    for m in module_gemm_a8w8_bpreshuffle module_gemm_a8w8_bpreshuffle_cktile; do \
      [ -f aiter/jit/$m.so ] || GPU_ARCHS="${GPU_ARCH_LIST}" CU_NUM=256 python3 /tmp/scripts/aiter_prebuild_module.py $m; \
      rm -rf aiter/jit/build/$m/build; \
    done

# MegaMoEInternode's MoRI NIC rings must sit in pinned host memory for GPU-direct RDMA on these VFs; the DP16/EP16
# decode recipe preloads it (LD_PRELOAD=/opt/infx/lib/ringshim3.so RINGSHIM_MODE=lib).
RUN --mount=type=bind,source=image/tools,target=/tmp/tools \
    set -eux; mkdir -p ${INFX_ROOT}/lib; \
    gcc -O2 -shared -fPIC -o ${INFX_ROOT}/lib/ringshim3.so /tmp/tools/ringshim3.c -ldl -lpthread; \
    nm -D ${INFX_ROOT}/lib/ringshim3.so | grep -q ' T hipExtMallocWithFlags'

RUN --mount=type=bind,source=.,target=/tmp/ctx \
    set -eux; \
    { echo "base ${BASE_IMAGE}"; \
      echo "atom $(git -C /app/ATOM rev-parse HEAD) over ${ATOM_BASE_COMMIT}"; \
      echo "aiter $(git -C /app/aiter-test rev-parse HEAD) over ${AITER_BASE_COMMIT}"; \
      echo "amd_kernels ${AMD_KERNELS_COMMIT}"; \
      echo "mooncake ${MOONCAKE_REF}"; } > ${INFX_ROOT}/MANIFEST; \
    (cd /tmp/ctx && find image/patches image/tools tuned -type f | sort | xargs sha256sum) > ${INFX_ROOT}/SHA256SUMS
