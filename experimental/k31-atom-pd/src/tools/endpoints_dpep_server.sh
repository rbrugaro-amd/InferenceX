#!/bin/bash
# dpep_server.sh rank0|rank1|solo -- one Kimi-K3 decode instance as DP attention + EP MoE, standalone OpenAI server
# (no P/D connector), on the decode image with the k3pd/dp16ep16 overlay. One container (dp16-server) per node.
#   rank0 = DP coordinator node: global DP ranks 0-7 and the only HTTP front end (:$SERVER_PORT)
#   rank1 = worker node: global DP ranks 8-15, no HTTP
#   solo  = one node, DP8 + EP8 (MoRI intra-node), a smoke of the DP-attention side only (memory is tight: 227 GiB of
#           weights per GPU at EP8, so keep MNS small and prompts short)
# Knobs (env):
#   MODE=recipe  feasibility step 0c = upstream ATOM #2987 cell (models_atomesh.yaml kimi-k3-mxfp4-2p2d-dpa16-ep16-ll-
#                moriio-gsm8k, decode side): no DSpark, no prefix cache, ReplaySSM off, GMU 0.70, 32 seqs/rank, graphs 1..32.
#   MODE=opt     step 1 = our operating point on DP16: DSpark T=4, prefix caching, ReplaySSM on, GMU $GMU (0.88 default),
#                $MNS seqs/rank (40), graph ladder up to MNS*5 tokens.
#   MOE=unfused  MoRI EPv1 InterNodeV1LL dispatch -> aiter fused_moe -> combine, through MoRI's host proxy (works today).
#   MOE=fused    --moe-backend mega -> aiter MegaMoEInternode (the overlay's binding): GPU-driven cco rails, which on our
#                SR-IOV Pollara VFs need the ring shim (LD_PRELOAD, built into /scratch) and MORI_EP_DISABLE_RDMA_ATOMICS=1;
#                AITER_FIX=dir (default: the kernel agent's phase-4 fix, stale-L1 race in stage1.py, kernel suffix _pmap): every
#                file under dir is bind-mounted over /app/aiter-test (base md5 checked against aiter 0f8e5c18d); AITER_FIX=none =
#                image aiter. TUNE=stock (default with the fix: aiter's own table) or a CSV (e.g. $SAFE_TUNE = split_local=1
#                rows, the pre-fix workaround); MNBT=256 so the
#                operator capacity is 256 rows/rank (power of two >= max-num-batched-tokens).
#   EXTRA_MOUNTS="-v host:container:ro ..." (e.g. a tuned aiter CSV into /app/aiter-test/aiter/configs/model_configs/)
#   GMU MNS MNBT GRAPHS SPEC(0|1) PREFIX(0|1) EXTRA_ARGS EXTRA_ENV="A=1 B=2" STAMP WAIT_READY PROFILE(1 = arm torch profiler)
#   PD=1         step 2: the same instance as a Mooncake kv_consumer behind atomesh (arm_pd_dp16.sh queues it): log goes to
#                $PD_LOGDIR/decode-<stamp>.log, production decode env (dma-buf MRs, matched rails ionic_{gpu} + HCA overlay,
#                GEM pool, FP8 prefill attention off), host tier HT_BLOCKS (0 = off) per DP rank.
source /shared_nfs/rbrugaro/n7_dev/dp16ep16/kit/common.sh
WHO=${1:-}; R=$(dp_node_rank "$WHO") || exit 2; [ "$WHO" != solo ] && dp_check_host "$R"
MODE=${MODE:-recipe}; MOE=${MOE:-unfused}; STAMP=${STAMP:-$(date -u +%Y%m%d-%H%M)}; WAIT_READY=${WAIT_READY:-3600}
case $MODE in
  recipe) GMU=${GMU:-0.70}; MNS=${MNS:-32}; SPEC=${SPEC:-0}; PREFIX=${PREFIX:-0}; GRAPHS=${GRAPHS:-1,2,4,8,16,32}; RSSM=0;;
  opt)    GMU=${GMU:-0.88}; MNS=${MNS:-40}; SPEC=${SPEC:-1}; PREFIX=${PREFIX:-1}; RSSM=1
          GRAPHS=${GRAPHS:-$(seq -s, 4 4 $MNS | sed 's/^/1,2,/')};;   # 1,2,4..MNS step 4 (MNS must be a multiple of 4): every batch <= MNS is graphed (eager K3 DP decode faults)   # batch sizes (requests); x5 tokens with DSpark T=4
  *) echo "MODE must be recipe|opt"; exit 2;;
esac
case $MOE in unfused) MNBT=${MNBT:-8192}; PROXY=1;; fused) MNBT=${MNBT:-256}; PROXY=0;; *) echo "MOE must be unfused|fused"; exit 2;; esac
[ "$WHO" = solo ] && PROXY=0
TAG=${TAG:-${MODE}_${MOE}_${WHO}}; NAME=dp16-server; LOG=/out/${TAG}_${STAMP}.log; HL=$DPR/$(basename $LOG)
PD_MOUNT=""; if [ "${PD:-0}" = 1 ]; then : "${PD_LOGDIR:?PD=1 needs PD_LOGDIR (decode log dir of the run)}"; mkdir -p "$PD_LOGDIR"
  PD_MOUNT="-v $PD_LOGDIR:/pdlog"; LOG=/pdlog/decode-${STAMP}.log; HL=$PD_LOGDIR/decode-${STAMP}.log; fi
PROF=/out/prof_${TAG}_${STAMP}
[ "${DRY:-0}" = 1 ] || { docker rm -f $NAME >/dev/null 2>&1; sleep 5; dp_require_free_gpus; }
MOUNTS=$(dp_overlay_mounts) || exit 2
ENVF=$(mktemp); dp_mori_env "$PROXY" > "$ENVF"
cat >> "$ENVF" <<ENV
ATOM_HOST_IP=$( [ "$R" = 1 ] && echo $RANK1_IP || echo $RANK0_IP )
ATOM_ENABLE_REPLAYSSM=$RSSM
ATOM_DP_LM_HEAD_MODE=default
ATOM_LOG_LEVEL=${ATOM_LOG_LEVEL:-INFO}
HF_HUB_OFFLINE=1
PYTHONNOUSERSITE=1
PYTHONHASHSEED=0
AITER_SITUV2_A4W4=1
AITER_FLYDSL_STAGE2_FP8=1
ATOM_GDN_SSM_DTYPE=fp16
ATOM_USE_FLYDSL_GATHER_KV_B_PROJ=1
ATOM_USE_FLYDSL_FP8_PREFILL_ATTN=1
ATOM_STATE_CHECKPOINT_DEMAND=1
ENV
if [ "$MOE" = unfused ]; then
  cat >> "$ENVF" <<ENV
MORI_SHMEM_HEAP_SIZE=${HEAP:-16G}
ATOM_MORI_V1_LL=1
MORI_EP_BLOCK_NUM=${MORI_EP_BLOCK_NUM:-64}
MORI_EP_RDMA_BLOCK_NUM=${MORI_EP_RDMA_BLOCK_NUM:-32}
MORI_EP_WARP_PER_BLOCK=${MORI_EP_WARP_PER_BLOCK:-8}
ENV
else
  T=${TUNE:-stock}
  cat >> "$ENVF" <<ENV
RINGSHIM_MODE=${RINGSHIM_MODE:-lib}
MORI_EP_DISABLE_RDMA_ATOMICS=1
MORI_ENABLE_SDMA=1
MORI_NUM_QP_PER_PE=2
FLYDSL_RUNTIME_ENABLE_CACHE=1
ATOM_MEGA_INTERNODE_COMM_QUANT=${COMM_QUANT:-fp8}
ENV
  [ "$T" != stock ] && echo "AITER_CONFIG_MEGAMOE_INTERNODE=$T" >> "$ENVF"
fi
[ "$SPEC" = 1 ] && echo "ATOM_SPEC_LOSSLESS_SAMPLING=1" >> "$ENVF"
KV_ARGS=""; HCA_OVL=/shared_nfs/rbrugaro/n7_dev/atom-main-pp/overlay-hca/atom/utils/mooncake_hca.py
if [ "${PD:-0}" = 1 ]; then
  MYIP=$( [ "$R" = 1 ] && echo $RANK1_IP || echo $RANK0_IP )
  cat >> "$ENVF" <<ENV
MC_PROTOCOL=rdma
MC_GID_INDEX=1
MOONCAKE_DISABLE_HIP_DMABUF=0
ATOM_MOONCAKE_IB_DEVICE_FMT=ionic_{gpu}
ATOM_KV_HIP_GEM_POOL=${GEM_POOL:-1}
ATOM_KV_HOST_TIER_BLOCKS=${HT_BLOCKS:-0}
ENV
  sed -i 's/^ATOM_USE_FLYDSL_FP8_PREFILL_ATTN=1$/ATOM_USE_FLYDSL_FP8_PREFILL_ATTN=0/' "$ENVF"
  KV_ARGS="--kv-transfer-config '{\"kv_connector\":\"mooncake\",\"protocol\":\"rdma\",\"proxy_ip\":\"$MYIP\",\"handshake_port\":6301,\"state_transfer_slots\":0,\"kv_role\":\"kv_consumer\"}'"
  PD_MOUNT="$PD_MOUNT -v $HCA_OVL:/app/ATOM/atom/utils/mooncake_hca.py:ro"
fi
[ -n "${EXTRA_ENV:-}" ] && printf '%s\n' $EXTRA_ENV >> "$ENVF"
EXCL='"lm_head","model.embed_tokens","*self_attn.[qkv]_conv1d*","*self_attn.f_b_proj*","*block_sparse_moe.experts*","*block_sparse_moe.routed_expert_*","*vision_tower*","*mm_projector*"'
QUANT="{\"global_quant_config\":\"ptpc_fp8\",\"exclude_layer\":[$EXCL]}"
if [ "$WHO" = solo ]; then PAR="--tensor-parallel-size 8 --enable-dp-attention --enable-expert-parallel --all2all-backend low-latency"
else PAR="--tensor-parallel-size 8 --enable-dp-attention --enable-expert-parallel --all2all-backend low-latency -dp 2 --data-parallel-size-local 1 --data-parallel-rank $R --data-parallel-master-ip $RANK0_IP --data-parallel-master-port $DP_MASTER_PORT --data-parallel-base-port $DP_BASE_PORT"; fi
[ "$MOE" = fused ] && PAR="$PAR --moe-backend mega"
# GEMM_SET=v1: the GEMM agent's tuned TP1 a8w8 set (CSV merged via model_configs + the two rebuilt .so; all three together,
# per gemm_tune/ENABLE_v1.txt). Decode image (aiter 0f8e5c18d) only.
# GEMM_SET=v2: gemm_tune/v2/fp8_final (per v2/ENABLE_v2.txt; REPLACES v1, never mixed). FLYDSL_CACHE=dir mounts a (private,
# writable) copy of the FlyDSL JIT cache at /app/aiter-test/aiter/jit/flydsl_cache.
if [ -n "${GEMM_SET:-}" ]; then G=/shared_nfs/rbrugaro/n7_dev/dp16ep16/gemm_tune
  case $GEMM_SET in
    v1) GC=$G/v1_a8w8_bpreshuffle_tuned_gemm_kimik3dp16.csv; GS=$G/so_v1 ;;
    v2) GC=$G/v2/fp8_final/a8w8_bpreshuffle_tuned_gemm_kimik3dp16.csv; GS=$G/v2/fp8_final ;;
    v2full) GC=$G/v2/fp8_final/a8w8_bpreshuffle_tuned_gemm_kimik3dp16.csv; GS=$G/v2/fp8_final; GB=$G/v2/bf16_final/kimik3dp16_bf16_tuned_gemm.csv ;;   # v2 FP8 + BF16 table (ENABLE_v2.txt, 4 mounts)
    *) echo "GEMM_SET=$GEMM_SET: unknown (v1|v2|v2full)"; exit 2 ;;
  esac
  for f in $GC $GS/module_gemm_a8w8_bpreshuffle.so $GS/module_gemm_a8w8_bpreshuffle_cktile.so; do [ -f $f ] || { echo "GEMM_SET=$GEMM_SET: missing $f"; exit 2; }; done
  EXTRA_MOUNTS="${EXTRA_MOUNTS:-} -v $GC:/app/aiter-test/aiter/configs/model_configs/a8w8_bpreshuffle_tuned_gemm_kimik3dp16.csv:ro -v $GS/module_gemm_a8w8_bpreshuffle.so:/app/aiter-test/aiter/jit/module_gemm_a8w8_bpreshuffle.so:ro -v $GS/module_gemm_a8w8_bpreshuffle_cktile.so:/app/aiter-test/aiter/jit/module_gemm_a8w8_bpreshuffle_cktile.so:ro"
  [ -n "${GB:-}" ] && { [ -f $GB ] || { echo "GEMM_SET=$GEMM_SET: missing $GB"; exit 2; }; EXTRA_MOUNTS="$EXTRA_MOUNTS -v $GB:/app/aiter-test/aiter/configs/model_configs/kimik3dp16_bf16_tuned_gemm.csv:ro"; }
fi
[ -n "${FLYDSL_CACHE:-}" ] && { [ -d "$FLYDSL_CACHE" ] || { echo "FLYDSL_CACHE=$FLYDSL_CACHE missing"; exit 2; }; EXTRA_MOUNTS="${EXTRA_MOUNTS:-} -v $FLYDSL_CACHE:/app/aiter-test/aiter/jit/flydsl_cache"; }
FIX_MOUNT=""; AF=${AITER_FIX:-/shared_nfs/rbrugaro/n7_dev/megamoe-internode/phase4/aiter_fix}
if [ "$MOE" = fused ] && [ "$AF" != none ]; then
  for f in $(cd "$AF" && find . -type f -name '*.py' | sed 's|^\./||'); do
    want=$(git -C /shared_nfs/rbrugaro/n7_dev/aiter-ref -c gc.auto=0 show "0f8e5c18d:$f" 2>/dev/null | md5sum | cut -d' ' -f1)
    [ "${DRY:-0}" = 1 ] || { got=$(docker run --rm --entrypoint md5sum "$IMG" "/app/aiter-test/$f" 2>/dev/null | cut -d' ' -f1)
      [ "$got" = "$want" ] || { echo "AITER_FIX base mismatch for $f: image $got vs 0f8e5c18d $want"; exit 2; }; }
    FIX_MOUNT="$FIX_MOUNT -v $AF/$f:/app/aiter-test/$f:ro"; done; echo "aiter fix files: $FIX_MOUNT"; fi
SPEC_ARGS=""; [ "$SPEC" = 1 ] && SPEC_ARGS="--method dspark --draft-model $DRAFT_MODEL_PATH --num-speculative-tokens 4"
PFX="--no-enable_prefix_caching"; [ "$PREFIX" = 1 ] && PFX="--enable_prefix_caching"
PROF_ARGS=""; [ "${PROFILE:-1}" = 1 ] && { PROF_ARGS="--torch-profiler-dir $PROF"; mkdir -p "$DPR/$(basename $PROF)"; }
CMD="python3 -m atom.entrypoints.openai_server --model $MODEL_PATH --served-model-name moonshotai/Kimi-K3 --host 0.0.0.0 --trust-remote-code \
 $PAR --kv_cache_dtype fp8 --block-size 128 $PFX --gpu-memory-utilization $GMU --max-num-seqs $MNS \
 --max-num-batched-tokens $MNBT --state-checkpoint-interval-tokens -1 --online_quant_config '$QUANT' --tool-call-parser kimi_k3 \
 --cudagraph-mode FULL --cudagraph-capture-sizes '[$GRAPHS]' $SPEC_ARGS $PROF_ARGS --level 3 \
 --default-chat-template-kwargs '{\"thinking\":false}' --server-port $SERVER_PORT $KV_ARGS ${EXTRA_ARGS:-}"
# The overlay replaces image files; refuse when the image's copy is not the one the overlay was cut against.
[ "${DRY:-0}" = 1 ] || bash $KIT/check_overlay.sh || { [ "${FORCE_OVERLAY:-0}" = 1 ] || exit 2; }
PRE="python3 -c 'import atom.model_ops.fused_moe.flydsl_mega_internode as m; print(\"overlay import ok\", m.__file__)'"
[ "$MOE" = fused ] && PRE="$PRE && gcc -O2 -shared -fPIC -o /scratch/ringshim3.so $SHIM_SRC -ldl -lpthread && export LD_PRELOAD=/scratch/ringshim3.so && echo shim built"
echo "dpep_server: who=$WHO rank=$R MODE=$MODE MOE=$MOE aiter_fix=$( [ "$MOE" = fused ] && echo $AF || echo -) tune=${T:-n/a} GMU=$GMU MNS=$MNS MNBT=$MNBT SPEC=$SPEC PREFIX=$PREFIX proxy=$PROXY img=$IMG overlay=$(cat $OVL/SOURCE_COMMIT) stamp=$STAMP $(date -u +%FT%TZ)"
echo "extra mounts: ${EXTRA_MOUNTS:-none}"
echo "CMD: $CMD"; echo "ENV:"; sed 's/^/  /' "$ENVF"
if [ "${DRY:-0}" = 1 ]; then echo "--- DRY: inner shell would run:"; bash -c "printf '%s\n' $CMD" | head -80; echo "PRE: $PRE"; rm -f "$ENVF"; exit 0; fi
docker run -d --name "$NAME" $(dp_docker_common) $MOUNTS $PD_MOUNT $FIX_MOUNT ${EXTRA_MOUNTS:-} $(env_file_args "$ENVF") --entrypoint bash "$IMG" -c "cd / && { $PRE; } > $LOG.pre 2>&1 && exec $CMD > $LOG 2>&1"
rm -f "$ENVF"; t0=$(date +%s)
READY='ready to accept'; [ "$R" = 1 ] && [ "$WHO" != solo ] && READY='worker node for global DP ranks'
until grep -aq "$READY" "$HL" 2>/dev/null || grep -aqE 'Traceback|died unexpectedly' "$HL" 2>/dev/null \
      || [ $(( $(date +%s)-t0 )) -gt "$WAIT_READY" ] || ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; do sleep 15; done
echo "--- pre-run (overlay check / shim build):"; cat "$HL.pre" 2>/dev/null | tail -20
echo "$WHO: ready=$(grep -ac "$READY" "$HL" 2>/dev/null) err=$(grep -acE 'Traceback|died unexpectedly' "$HL" 2>/dev/null) after $(( $(date +%s)-t0 ))s $(date -u +%T); container: $(docker ps -a --format '{{.Names}} {{.Status}}' | grep "^$NAME")"
grep -aE 'Traceback' -A12 "$HL" 2>/dev/null | head -30 | cut -c1-220
echo "--- read-outs:"
grep -am3 -oE 'Memory budget.*' "$HL" | cut -c1-260
grep -aE 'MEGA-INTERNODE|MegaMoEInternode|ringshim2|mori|all2all|InterNodeV1LL|EpDispatch|host.proxy|discarding|DSpark|dspark|lossless|mono decode|data parallel|worker node|Capturing' "$HL" | cut -c1-200 | sort | uniq -c | sort -rn | head -25
echo "server log: $HL ; container stays up until cleanup.sh"
