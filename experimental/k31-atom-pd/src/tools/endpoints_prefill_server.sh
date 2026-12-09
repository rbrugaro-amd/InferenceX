#!/bin/bash
# N-arm copy (2026-11-21) of handoff/run/server.sh for the forward-port image k3pd-atom-pp8-radix:n1119-20261121b (nightly
# 83d073f0b + the run-F overlays 0101-0104 + 0105 GQA producer relay + RadixArk decode subset + opus-mla + Mooncake #5584, all
# BAKED: PATCH=0, no bind mounts on either side). Same file as the G-arm copy (EXTRA_SERVER_ARGS-last fix, VARLEN_VERIFY knob,
# OPT_PROFILE=radixark exports ATOM_K3_DRAFT_ATTN=split_kv_fast unless ATOM_K3_DRAFT_ATTN=off): arm N-mla passes
# ATOM_K3_DRAFT_ATTN=off (Inferact MLA drafter, spec 4), arm N-gqa keeps split_kv_fast (RadixArk GQA drafter, spec 3, both sides).
# server.sh <prefill|decode>: runs INSIDE the ATOM container (up.sh starts it).
# Upstream recipe ATOM recipes/mesh/Agentic-Kimi-K3.md (1P1D, TP8/DCP8 both sides,
# DSpark 4, Mooncake P->D, LMCache CPU offload on prefill only). Deviations from
# the recipe: MC_PROTOCOL (tcp on the 10 GbE test nodes, rdma on a real cluster),
# local model paths, HF_HUB_OFFLINE=1, and no --spec-decode-acceptance-length
# (the recipe says to omit it for correctness runs).
set -euo pipefail
ROLE=$1
export MODEL_PATH="${MODEL_PATH:?path to moonshotai/Kimi-K3 snapshot f831ab66814297da540d832a5235f8e904f29d06}"
export DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:?path to the DSpark drafter (N-mla: pd.env Inferact cf6b8244; N-gqa: /shared_nfs/huggingface_models/RadixArk/Kimi-K3-DSpark on BOTH sides)}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-moonshotai/Kimi-K3}"
export CONC="${CONC:-72}"
export ATOM_HOST_IP="${ATOM_HOST_IP:?IP of this node on the KV-transfer network}"
MC_PROTOCOL="${MC_PROTOCOL:-rdma}"   # rdma | tcp
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export AITER_SITUV2_A4W4=1
export AITER_QUICK_REDUCE_QUANTIZATION=INT4
export AITER_FLYDSL_STAGE2_FP8=1
export ATOM_GDN_SSM_DTYPE=fp16
export ATOM_USE_FLYDSL_GATHER_KV_B_PROJ=1
export ATOM_USE_FLYDSL_FP8_PREFILL_ATTN=1
export ATOM_ENABLE_REPLAYSSM=1
export ATOM_STATE_CHECKPOINT_DEMAND=1
case "${CONC}" in
  48) export AITER_REUSE_IDENTICAL_COMM_GROUPS=0 ;;
  56|72|88) export AITER_REUSE_IDENTICAL_COMM_GROUPS=1 ;;
  *) export AITER_REUSE_IDENTICAL_COMM_GROUPS=1; echo "CONC=${CONC} is outside the recipe bands (48,56,72,88): unvalidated upstream; using the >=56 settings" >&2 ;;
esac
MAX_NUM_SEQS="${MAX_NUM_SEQS:-$((2 * CONC))}"

# OPT_PROFILE=radixark: the MLPerf endpoints submission's kernel/numerics tuning (configs/kimi-k3/mi355x/atom/server_C128.env
# on main) for the optimised image (docker/kimi-k3/Dockerfile.atom-pd). Only the per-engine knobs; the single-node
# mixed-scheduling knobs (ATOM_PREFILL_DECODE_INTERVAL, ATOM_PREFILL_DELAYER_*) and its lmcache-only kv config are not P/D-applicable.
OPT_ARGS=()
if [ "${OPT_PROFILE:-}" = radixark ]; then
  export OPUS_MLA_ITEM_CAP="${OPUS_MLA_ITEM_CAP:-2048}" ATOM_OPUS_MLA=1 OPUS_MLA_MAX_BS="${OPUS_MLA_MAX_BS:-${MAX_NUM_SEQS}}" OPUS_MLA_MIN_BATCH=1 ATOM_SPEC_LOSSLESS_SAMPLING=1
  # ATOM_K3_DRAFT_ATTN=split_kv_fast (series 0003/0012): the GQA drafter's split-KV block read, decode-local (read side
  # only; the producer writes the same pool bytes). G arm serves the RadixArk GQA drafter, so it is ON here as in the
  # submission profile. ATOM_K3_DRAFT_ATTN=off keeps the aiter unified_attention read (fallback if split_kv misbehaves).
  export ATOM_K3_DRAFT_ATTN="${ATOM_K3_DRAFT_ATTN:-split_kv_fast}"; [ "${ATOM_K3_DRAFT_ATTN}" = off ] && unset ATOM_K3_DRAFT_ATTN
  export ATOM_MOE_PASS_ROWS=0 ATOM_MLA_ABSORB_BF16=1 ATOM_K3_ROUTED_MXFP4=1
  # ATOM_K3_KDA_MIDSTEP_CKPT=1 (submission patch 0006) is NOT set: with the P/D state-slot snapshot it raises
  # "two snapshot targets in one segment" in flash_kda._build_snapshots (seen 2026-11-19 22:32 UTC); mid-step
  # checkpoints serve single-node prefix reuse, in P/D the KDA state travels through the Mooncake slots.
  export ATOM_VARLEN_DEBUG=1 ATOM_OFFLOAD_ASYNC_LOOKUP=1 ATOM_ENABLE_QK_NORM_ROPE_CACHE_QUANT_FUSION=1
  export ATOM_PREFIX_CACHE_POLICY=slru AITER_QUICK_REDUCE_MAX_SIZE_BYTES_MB=512 AITER_LOG_LEVEL=WARNING OFFLOAD_KV_FOR_HYBRID=1
  # VARLEN_VERIFY (default 0 here): series 0008's adaptive ragged verify. The MLA drafter has no confidence head, so
  # varlen can only trade verify width against step time; OFF is the control arm, ON (=1) the second A/B arm.
  # --dcp-config a2a stays explicit: the nightly's "auto" resolves to the #3048 mailbox merge, this image has no mailbox.
  VARLEN_VERIFY="${VARLEN_VERIFY:-0}"; VV=false; [ "${VARLEN_VERIFY}" = 1 ] && VV=true
  OPT_ARGS=(--attn-prefill-chunk-size 65536 --dcp-config '{"comm_backend":"a2a"}'
            --dspark-config "{\"varlen_verify\":${VV},\"varlen_graph_interval\":8,\"varlen_chunk_aware\":false}")
  MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
  echo "OPT_PROFILE=radixark: submission tuning env + args enabled (N-arm copy: ATOM_K3_DRAFT_ATTN=${ATOM_K3_DRAFT_ATTN:-unset}, VARLEN_VERIFY=${VARLEN_VERIFY}, OPUS_MLA_MAX_BS=${OPUS_MLA_MAX_BS})" >&2
fi
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"

# PREFILL_PP=8 (prefill role only): pipeline-parallel prefill, 8 stages x TP1, no DCP, eager (ATOM asserts
# --enforce-eager for pipeline_parallel_size > 1; upstream's CPP8 cells pass it too). Decode stays TP8/DCP8 (a
# kv_consumer refuses PP > 1; decode TP must be a multiple of prefill TP, PR #3069). PP->DCP transfer needs ATOM
# PRs #2709/#3068/#3069/#3070 (nightlies >= 2026-11-19). Layer split: the hand split measured in PR #3594 (kv_balanced;
# the last stage keeps 4 target layers because it also binds the 5 DSpark draft KV layers and lm_head); every stage
# must hold >= 1 KDA layer. ATOM_PP_MAX_INFLIGHT per #3070 docs (16 at C88). LMCACHE_MAX_LOCAL_CPU_SIZE is rescaled per
# stage by ATOM (scale_cpu_size_for_pp: X * pp * local_layers / 94), so X stays the per-rank average.
PREFILL_PP="${PREFILL_PP:-1}"
if [ "$ROLE" = prefill ] && [ "$PREFILL_PP" -gt 1 ]; then
  # PREFILL_TP (diagnostics, default 1): TP per PP stage, e.g. PREFILL_PP=2 PREFILL_TP=4 = upstream's validated PP2 x TP4 cell.
  PARALLEL_ARGS=(--pipeline-parallel-size "$PREFILL_PP" --tensor-parallel-size "${PREFILL_TP:-1}" --enforce-eager)
  if [ "$PREFILL_PP" = 8 ]; then
    export VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION-13,13,13,13,13,12,12,4}"
    [ -z "$VLLM_PP_LAYER_PARTITION" ] && unset VLLM_PP_LAYER_PARTITION
  fi
  export ATOM_PP_MAX_INFLIGHT="${ATOM_PP_MAX_INFLIGHT:-16}"
  # Under TP1 the KDA gate projection f_b_proj is a [12288 x 128] FP8 GEMM (K=128); aiter's a8w8_bpreshuffle heuristic
  # rejects K<192 and there is no tuned config for it (first PP8 request crashed stage 0, 2026-11-20 00:38 UTC).
  # Keep it BF16 (128 x 12288 weights per layer, negligible). Under TP8 the same layer never reached that dispatch.
  [ "${PREFILL_TP:-1}" = 1 ] && EXTRA_QUANT_EXCLUDE="${EXTRA_QUANT_EXCLUDE:-\"*f_b_proj*\"}"
  [ "${OPT_PROFILE:-}" = radixark ] && echo "WARNING: OPT_PROFILE=radixark is unvalidated with PREFILL_PP>1" >&2
  echo "PREFILL_PP=${PREFILL_PP}: pipeline-parallel prefill, TP1 per stage, eager; VLLM_PP_LAYER_PARTITION=${VLLM_PP_LAYER_PARTITION:-<atom default>} ATOM_PP_MAX_INFLIGHT=${ATOM_PP_MAX_INFLIGHT}" >&2
else
  PARALLEL_ARGS=(--tensor-parallel-size 8 --decode-context-parallel-size 8)
fi
   # recipe default 2*CONC; override (e.g. =CONC) to shrink the decode graph set and free KV
EXCL='"lm_head","model.embed_tokens","*self_attn.[qkv]_conv1d*","*block_sparse_moe.experts*","*block_sparse_moe.routed_expert_*","*vision_tower*","*mm_projector*"'
[ -n "${EXTRA_QUANT_EXCLUDE:-}" ] && EXCL="$EXCL,$EXTRA_QUANT_EXCLUDE"
ONLINE_QUANT_CONFIG="{\"global_quant_config\":\"ptpc_fp8\",\"exclude_layer\":[$EXCL]}"
echo "ONLINE_QUANT_CONFIG=$ONLINE_QUANT_CONFIG"
# Diagnostics knobs: PREFIX_CACHING=0 drops --enable_prefix_caching; EXTRA_SERVER_ARGS appends raw args LAST on the
# final command line (after every role-specific arg, incl. the decode CUDA-graph ladder), so a later argparse occurrence
# overrides an earlier one, e.g. "--state-checkpoint-interval-tokens 0" or "--cudagraph-capture-sizes [1,2,4,...]".
PREFIX_CACHE_ARGS=(--enable_prefix_caching); [ "${PREFIX_CACHING:-1}" = 0 ] && PREFIX_CACHE_ARGS=()
# SPEC_OFF=1 (diagnostics): no DSpark drafter at all (NUM_SPEC_TOKENS=0 is not accepted by the engine).
SPEC_ARGS=(--method dspark --draft-model "${DRAFT_MODEL_PATH}" --num-speculative-tokens "${NUM_SPEC_TOKENS:-4}"); [ "${SPEC_OFF:-0}" = 1 ] && SPEC_ARGS=()
EXTRA_SERVER_ARR=(); [ -n "${EXTRA_SERVER_ARGS:-}" ] && read -ra EXTRA_SERVER_ARR <<< "${EXTRA_SERVER_ARGS}"
COMMON_ARGS=(
  --model "${MODEL_PATH}" --served-model-name "${SERVED_MODEL_NAME}" --host 0.0.0.0 --trust-remote-code
  "${PARALLEL_ARGS[@]}" --kv_cache_dtype fp8 --block-size 128
  "${PREFIX_CACHE_ARGS[@]}" --gpu-memory-utilization "${GPU_MEM_UTIL:-0.90}" --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" --state-checkpoint-interval-tokens -1 "${OPT_ARGS[@]}"
  "${SPEC_ARGS[@]}"
  --online_quant_config "${ONLINE_QUANT_CONFIG}" --tool-call-parser kimi_k3
)
cd /
python3 -c "import atom,triton;print('atom',atom.__file__,'triton',triton.__version__)"
git -C /app/ATOM log -1 --format='ATOM %h %cd %s' 2>/dev/null || true
md5sum /app/ATOM/atom/model_engine/block_manager.py /app/ATOM/atom/kv_transfer/disaggregation/mooncake/mooncake_connector.py
# GEM-pool mode (Mooncake #5584): fingerprint what is actually in the container.
md5sum /app/ATOM/atom/model_engine/model_runner.py /app/ATOM/atom/utils/hip_gem_pool.py 2>/dev/null
sha256sum /opt/venv/lib/python3.12/site-packages/mooncake/engine*.so /opt/venv/lib/python3.12/site-packages/mooncake/hip_gem_allocator.so 2>/dev/null | cut -c1-16,65-
echo "DRAFT_MODEL_PATH=${DRAFT_MODEL_PATH} NUM_SPEC_TOKENS=${NUM_SPEC_TOKENS:-4} OPT_PROFILE=${OPT_PROFILE:-none} MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS}"
echo "PREFILL_PP=${PREFILL_PP} PARALLEL_ARGS=${PARALLEL_ARGS[*]} VLLM_PP_LAYER_PARTITION=${VLLM_PP_LAYER_PARTITION:-unset} ATOM_PP_MAX_INFLIGHT=${ATOM_PP_MAX_INFLIGHT:-unset}"
echo "ATOM_KV_HIP_GEM_POOL=${ATOM_KV_HIP_GEM_POOL:-unset} ATOM_KV_HIP_GEM_PIN_NIC_FMT=${ATOM_KV_HIP_GEM_PIN_NIC_FMT:-unset} GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}"
# STATE_TRANSFER_SLOTS (default 0 = off): #3571 state transfer slots on the Mooncake producer (port: spur/pp8/port-3571); key goes on the mooncake entry.
MC="\"kv_connector\":\"mooncake\",\"protocol\":\"${MC_PROTOCOL}\",\"proxy_ip\":\"${ATOM_HOST_IP}\",\"handshake_port\":6301,\"state_transfer_slots\":${STATE_TRANSFER_SLOTS:-0}"
if [ "$ROLE" = prefill ]; then
  if [ "${LMCACHE_OFFLOAD:-1}" = 1 ]; then
    export LMCACHE_LOCAL_CPU=True LMCACHE_MAX_LOCAL_CPU_SIZE="${LMCACHE_MAX_LOCAL_CPU_SIZE:-224}" OFFLOAD_STATE_CPU_SIZE="${OFFLOAD_STATE_CPU_SIZE:-128}"
    # LMCACHE_NUMA_MODE_PREFILL (default auto = the record recipe): "unset" drops LMCache NUMA mode, so the pinned CPU pool comes
    # from hipHostMalloc instead of the NUMA userptr pin -- removes the node-186 prefill stall (spur/n7/results/
    # LMCACHE_PREFILL_STALL_2026-12-03.md "Test results"); any other value is passed through as LMCACHE_NUMA_MODE.
    export LMCACHE_CHUNK_SIZE=1024 LMCACHE_NUMA_MODE=${LMCACHE_NUMA_MODE_PREFILL:-auto}
    if [ "$LMCACHE_NUMA_MODE" = unset ]; then unset LMCACHE_NUMA_MODE; echo "LMCACHE_NUMA_MODE unset (LMCACHE_NUMA_MODE_PREFILL=unset)" >&2; fi
    export ATOM_NUMA_BIND=1 ATOM_NUMA_NODE="${ATOM_NUMA_NODE:-0,0,0,0,1,1,1,1}" ATOM_AUTO_NUMA_BIND=0
    export OFFLOAD_PROFILE=1 OFFLOAD_GPU_STAGING_CHUNKS=32
    KV="{\"kv_connector\":\"multi\",\"connectors\":[{${MC},\"kv_role\":\"kv_producer\"},{\"kv_connector\":\"lmcache_offload\",\"kv_role\":\"offload\"}]}"
  else
    # LMCACHE_OFFLOAD=0: Spur experiment (see spur/results/DEEP_DIVE_2026-11-19.md): no CPU offload tier on prefill;
    # the Mooncake producer alone, prefix cache lives in HBM only, evictions recompute.
    echo "LMCACHE_OFFLOAD=0: prefill runs without the lmcache_offload connector" >&2
    export ATOM_NUMA_BIND=1 ATOM_NUMA_NODE="${ATOM_NUMA_NODE:-0,0,0,0,1,1,1,1}" ATOM_AUTO_NUMA_BIND=0
    KV="{${MC},\"kv_role\":\"kv_producer\"}"
  fi
  # SOLO=1 (diagnostics): a standalone server on 8010 with no P/D connector, same parallelism/quant/draft as the prefill.
  if [ "${SOLO:-0}" = 1 ]; then exec python3 -m atom.entrypoints.openai_server "${COMMON_ARGS[@]}" --server-port 8010 "${EXTRA_SERVER_ARR[@]}"; fi
  exec python3 -m atom.entrypoints.openai_server "${COMMON_ARGS[@]}" --server-port 8010 --kv-transfer-config "$KV" "${EXTRA_SERVER_ARR[@]}"
elif [ "$ROLE" = decode ]; then
  KV="{${MC},\"kv_role\":\"kv_consumer\"}"
  # CUDA-graph ladder. Default: every size 1..GRAPH_MAX (GRAPH_MAX defaults to 5*MAX_NUM_SEQS = DSpark verify width x
  # residency; 1600 graphs at MAX_NUM_SEQS=320 = ~8.5 min of capture and ~8 GB less KV than a sparse ladder).
  # GRAPH_LADDER_DEFAULT=0 drops the default ladder so that a "--cudagraph-capture-sizes [...]" passed in
  # EXTRA_SERVER_ARGS is the only one on the line; it is dropped automatically when EXTRA_SERVER_ARGS carries one.
  # (Until 2026-11-21 the default ladder was appended AFTER EXTRA_SERVER_ARGS and silently won: run 7's 28-size
  # "decodeE1" ladder never took effect, the decode captured 1600 graphs.)
  GRAPH_ARGS=(--cudagraph-mode FULL)
  case " ${EXTRA_SERVER_ARGS:-} " in *" --cudagraph-capture-sizes "*) GRAPH_LADDER_DEFAULT="${GRAPH_LADDER_DEFAULT:-0}" ;; esac
  if [ "${GRAPH_LADDER_DEFAULT:-1}" != 0 ]; then
    GRAPH_MAX="${GRAPH_MAX:-$((MAX_NUM_SEQS * 5))}"
    GRAPH_ARGS+=(--cudagraph-capture-sizes "[$(seq -s, 1 "${GRAPH_MAX}")]")
    echo "cudagraph ladder: default 1..${GRAPH_MAX} (GRAPH_LADDER_DEFAULT=0 or a --cudagraph-capture-sizes in EXTRA_SERVER_ARGS replaces it)" >&2
  else
    echo "cudagraph ladder: default skipped; EXTRA_SERVER_ARGS='${EXTRA_SERVER_ARGS:-}' (engine default [1..8,16,..,512] if it carries no ladder)" >&2
  fi
  exec python3 -m atom.entrypoints.openai_server "${COMMON_ARGS[@]}" --server-port 8020 --level 3 \
    "${GRAPH_ARGS[@]}" --kv-transfer-config "$KV" "${EXTRA_SERVER_ARR[@]}"
else
  echo "usage: server.sh prefill|decode" >&2; exit 2
fi
