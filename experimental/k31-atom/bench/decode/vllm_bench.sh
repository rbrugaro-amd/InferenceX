#!/bin/bash
# vllm_bench.sh <label>: runs ON a node (runner queue). The vLLM reference decode (InferenceX C=64 repro, decode0's
# exact argv/env, /shared_nfs/rbrugaro/infx_k31_atom/runs/20261211T0214Z_k31-vllm-c64-repro/decode0) as one aggregated
# TP8/DCP8 server on this node, with the same client as the ATOM bench (decode_bench.py, same prompts, same windows).
# Changes vs the P/D decode: no --kv-transfer-config (no MoRI-IO / UMBP) and so no k31_pd_preparation (needs a connector), real verification (no synthetic acceptance),
# --stream-interval 1 (one chunk a step: the client's step clock), --max-num-seqs 24, --max-num-batched-tokens 8192
# (it prefills its own prompts), cudagraph sizes 1..120 (24 x 5 tokens), MoRI/UMBP/P-D env dropped.
# Knobs: PROF=0|1 (1: --profiler-config + VLLM_TORCH_PROFILER_DIR, and profiler windows at PROF_BS), BS, PROF_BS,
# WIN, PROF_WIN, GMU (gpu-memory-utilization, default 0.95 as the reference), IMG.
set -eo pipefail
source "$SITE_ENV"
LABEL=${1:-vllm}
IMG=${IMG:-vllm/vllm-openai-rocm@sha256:b600bb42f82e3ce0102eb10a8deb80d83b7f4f300da19e65271b828e1925b6d2}
PROF=${PROF:-0}; case $LABEL in realctx*) PROF=1; PROF_BS=${PROF_BS:-18};; esac  # realistic mixes: also a B=18 trace
 BS=${BS:-8 12 16 18 24}; PROF_BS=${PROF_BS:-12 18}; WIN=${WIN:-20}; PROF_WIN=${PROF_WIN:-2}
GMU=${GMU:-0.95}; MAX_SEQS=${MAX_SEQS:-24}; SETTLE=${SETTLE:-3}; COOL=${COOL:-5}
PROMPTS=${PROMPTS:-/shared_nfs/rbrugaro/infx_k31_atom/runs/k2bw/agentx_prompts.json}
BENCH=$(cd $DRV/../bench/decode && pwd)
RUN=$RUNS_DIR/$(date -u +%Y%m%dT%H%MZ)_vbench-$LABEL; SCR=$NODE_SCRATCH/dprof/$(basename $RUN)
TR=${TRACES:-/shared_nfs/rbrugaro/infx_k31_atom_v2/traces}
mkdir -p $RUN/node $SCR/torch_prof $NODE_SCRATCH/vllm-hf $TR
say() { echo "$(date -u +%T) vbench: $*" | tee -a $RUN/bench.log; }
NAME=infx-vllm-vbench; PORT=6100; EP=localhost:$PORT; MODEL=moonshotai/Kimi-K3.1-Pro
cleanup() { docker rm -f $NAME >/dev/null 2>&1 || true
  docker run --rm -v $RUN:/r -v $SCR:/s --entrypoint chown $IMG -hR $(id -u):$(id -g) /r /s >/dev/null 2>&1 || true; }
trap cleanup EXIT

busy=$(docker ps --format '{{.Names}}' | grep -v "^crusoe" || true)
[ -z "$busy" ] || { say "REFUSING: containers running: $busy"; exit 2; }

caps=$(python3 -c "print(','.join(str(i) for i in range(1, 5 * $MAX_SEQS + 1)))")
COMP="{\"mode\":3,\"cudagraph_mode\":\"FULL_AND_PIECEWISE\",\"max_cudagraph_capture_size\":$((5 * MAX_SEQS)),\"custom_ops\":[\"+fused_rms_norm_gated\"],\"cudagraph_capture_sizes\":[$caps]}"
SPEC="{\"model\": \"/shared_nfs/huggingface_models/Kimi-K3.1-Pro-DSpark\", \"num_speculative_tokens\": 4, \"method\": \"dspark\", \"attention_backend\": \"KIMI_K3_FLYDSL_SWA_GQA\", \"draft_sample_method\": \"${DRAFT_SAMPLE:-probabilistic}\"${SYNTH_AL:+, \"rejection_sample_method\": \"synthetic\", \"synthetic_acceptance_length\": $SYNTH_AL}}"
ARGV=(vllm serve $MODEL_PATH --host 0.0.0.0 --port $PORT --device-ids 0,1,2,3,4,5,6,7
  --additional-config '{"kda_prefill_backend":"fused","k31_sp_aux_projection":true}'
  --attention-config '{"indexer_kv_dtype":"mxfp4"}' --block-size 64 --compilation-config "$COMP"
  --cp-kv-cache-interleave-size 1 --dcp-comm-backend a2a --decode-context-parallel-size 8 --enable-prefix-caching
  --enable-prompt-tokens-details --gpu-memory-utilization $GMU --kernel-config '{"amd_kernels":{"enabled":true}}'
  --kv-cache-dtype fp8 --language-model-only --load-format fastsafetensors --mamba-cache-mode align
  --mamba-ssm-cache-dtype float32 --max-model-len 1048576 --max-num-batched-tokens 8192 --max-num-seqs $MAX_SEQS
  --moe-backend auto --prefix-cache-retention-interval 0 --prefix-match-unit 1280 --scheduling-policy fcfs --seed 42
  --served-model-name $MODEL --speculative-config "$SPEC" --stream-interval 1 --tensor-parallel-size 8
  --trust-remote-code --use-replayssm --watermark 0.02)
[ "$PROF" = 1 ] && ARGV+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"/logs/torch_prof","torch_profiler_with_stack":false,"torch_profiler_record_shapes":false,"torch_profiler_use_gzip":true,"ignore_frontend":true}')

# decode0's container.env minus MoRI/UMBP/P-D/profiler entries.
cat > $RUN/node/container.env <<ENV
HIPBLASLT_WORKSPACE_SIZE=98304
VLLM_ROCM_USE_AITER=1
VLLM_USE_V2_MODEL_RUNNER=1
VLLM_ROCM_USE_AITER_MOE_SITUV2=1
AITER_BF16_FP8_MOE_BOUND=0
VLLM_ROCM_USE_AITER_FLYDSL_SPARSE_MLA=1
VLLM_SSM_CONV_STATE_LAYOUT=DS
VLLM_KV_CACHE_LAYOUT=BLHNC
VLLM_ENGINE_READY_TIMEOUT_S=7200
VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1200
VLLM_FASTSAFETENSORS_QUEUE_SIZE=-1
PYTHONHASHSEED=42
THP_MEM_ALLOC_ENABLE=1
NCCL_DMABUF_ENABLE=0
HF_HOME=/hf_hub_cache
HF_HUB_CACHE=/hf_hub_cache/hub
HF_HUB_OFFLINE=0
NCCL_SOCKET_IFNAME=$NIC
GLOO_SOCKET_IFNAME=$NIC
VLLM_ROCM_AITER_MLA_ASM_PADDING=asm
VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE
HSA_NO_SCRATCH_RECLAIM=0
VLLM_USE_BREAKABLE_CUDAGRAPH=0
VLLM_ROCM_DCP_AITER_ALLGATHER=1
PYTORCH_CUDA_ALLOC_CONF=backend:native,expandable_segments:False
VLLM_ROCM_MEM_HEADROOM_GIB=5
VLLM_ROCM_DCP_VUP_RS=1
VLLM_ROCM_DSA_MULTISTREAM=1
OMP_NUM_THREADS=8
VLLM_ROCM_K31_MEGA_MOE_MTPR=4096
AITER_MEGA_MOE_PRELOAD=1
AITER_MEGA_LARGE_M=1
AITER_MEGA_LARGE_M_A4W4=1
VLLM_ROCM_K31_LATENT_UP_PROJ_DP=1
VLLM_ROCM_K31_SHARED_EXPERT_DP=1
NCCL_BUFFSIZE=1048576
VLLM_ROCM_ALL_GATHER_USE_PYNCCL=1
VLLM_DCP_A2A_USE_PYNCCL=1
VLLM_KIMI_AKR_QGATHER=0
VLLM_ROCM_DCP_KVGATHER_CHUNK_BYTES=536870912
VLLM_ROCM_K31_MEGA_MOE_MAIN_MTPR=1024
VLLM_ROCM_DCP_A2A_CHUNK_ROWS=2048
VLLM_ROCM_DCP_SHARDQ=1
VLLM_ROCM_MLA_FP8_KV=1
K31_EXPERIMENT_FP8_PV=1
ENV
[ "$PROF" = 1 ] && echo "VLLM_TORCH_PROFILER_DIR=/logs/torch_prof" >> $RUN/node/container.env
printf '%q ' "${ARGV[@]}" > $RUN/node/command.txt; echo >> $RUN/node/command.txt
docker image inspect $IMG --format '{{.Id}}' > $RUN/node/image.txt
say "run $RUN on $(hostname): PROF=$PROF BS='$BS' PROF_BS='$PROF_BS' GMU=$GMU image $(cat $RUN/node/image.txt)"

# AITER JIT modules built by an earlier launch (copied out of its container), so a relaunch does not rebuild them.
JIT=/opt/runtime-venv/lib/python3.12/site-packages/aiter/jit; JITM=""
[ -d $NODE_SCRATCH/vllm-aiter-jit/jit ] && JITM="-v $NODE_SCRATCH/vllm-aiter-jit/jit:$JIT"
docker rm -f $NAME >/dev/null 2>&1 || true
docker run -d --name $NAME $JITM --network host --ipc host --cap-add SYS_NICE --cap-add SYS_PTRACE --cap-add IPC_LOCK \
  --security-opt seccomp=unconfined --device /dev/kfd --device /dev/dri --device /dev/infiniband --group-add video \
  --ulimit memlock=-1 --ulimit nofile=1048576:1048576 --shm-size 256g \
  -v /shared_nfs:/shared_nfs -v $RUN/node:/logs -v $SCR/torch_prof:/logs/torch_prof -v $NODE_SCRATCH/vllm-hf:/hf_hub_cache \
  --env-file $RUN/node/container.env --entrypoint bash $IMG -c 'cd / && exec "$@" > /logs/server.log 2>&1' serve "${ARGV[@]}" >/dev/null
L=$RUN/node/server.log; t0=$(date +%s)
until grep -aq "Application startup complete." $L 2>/dev/null; do
  docker ps --format '{{.Names}}' | grep -qx $NAME || { say "FATAL: server exited: $(grep -aE 'Error|error' $L | tail -4 | cut -c1-300 | tr '\n' ' ')"; exit 1; }
  [ $(( $(date +%s) - t0 )) -lt 3600 ] || { say "FATAL: not ready in 60 min"; exit 1; }
  sleep 15
done
say "ready after $(( $(date +%s) - t0 )) s"
if [ -z "$JITM" ]; then  # keep this launch's AITER JIT builds for the next one
  mkdir -p $NODE_SCRATCH/vllm-aiter-jit && docker cp $NAME:$JIT $NODE_SCRATCH/vllm-aiter-jit/ && say "aiter jit saved: $(du -sh $NODE_SCRATCH/vllm-aiter-jit | cut -f1)" || say "aiter jit copy failed"
fi
out=$(curl -s -m 300 $EP/v1/completions -H 'Content-Type: application/json' -d "{\"model\":\"$MODEL\",\"prompt\":\"Question: What is 17*23?\\nAnswer:\",\"max_tokens\":16,\"temperature\":0}")
say "smoke: $(echo "$out" | head -c 300)"
if [ -n "${PROBE:-}" ]; then python3 -I $PROBE $EP $MODEL $RUN/probe.json > $RUN/probe.log 2>&1 || true; say "probe: $(tail -1 $RUN/probe.log)"; fi

D="python3 -I $BENCH/decode_bench.py"; COMMON=(--ep $EP --model $MODEL --prompts $PROMPTS)
DEC=(--log $L --k 4 --settle $SETTLE --max-tokens ${MAX_TOKENS:-8192} --temp none)
maxb=$(printf '%s\n' $BS $([ "$PROF" = 1 ] && echo $PROF_BS) | sort -n | tail -1)
$D pwarm "${COMMON[@]}" --n $maxb --conc 4 --out $RUN/pwarm.json > $RUN/bench_pwarm.log 2>&1 || { say "pwarm failed: $(tail -3 $RUN/bench_pwarm.log | tr '\n' ' ')"; exit 1; }
say "$(tail -1 $RUN/bench_pwarm.log | cut -c1-220)"
$D decode "${COMMON[@]}" "${DEC[@]}" --b $maxb --win 8 --out $RUN/dwarm.json > $RUN/bench_dwarm.log 2>&1 || say "warm decode: $(tail -1 $RUN/bench_dwarm.log)"
if true; then
  for tmp in ${TEMPS:-none}; do
  for b in $BS; do
    sleep $COOL
    tag=b$b; [ -z "$TEMPS" ] || tag=b${b}_t$tmp
    $D decode "${COMMON[@]}" "${DEC[@]}" ${PROMPTS_DIR:+--prompts $PROMPTS_DIR/prompts_b$b.json} --temp $tmp --b $b --win $WIN --out $RUN/$tag.json > $RUN/bench_$tag.log 2>&1 || say "B=$b failed: $(tail -1 $RUN/bench_$tag.log | cut -c1-200)"
    say "T=$tmp $(grep -a '^B=' $RUN/bench_$tag.log | tail -1 | cut -c1-330)"
  done
  done
fi
if [ "$PROF" = 1 ]; then
  for b in $PROF_BS; do
    sleep $COOL
    $D decode "${COMMON[@]}" "${DEC[@]}" ${PROMPTS_DIR:+--prompts $PROMPTS_DIR/prompts_b$b.json} --b $b --prof-win $PROF_WIN --out $RUN/prof_b$b.json > $RUN/bench_prof_b$b.log 2>&1 || say "prof B=$b failed: $(tail -1 $RUN/bench_prof_b$b.log | cut -c1-200)"
    sleep 40
    mkdir -p $SCR/prof_b$b; mv $SCR/torch_prof/* $SCR/prof_b$b/ 2>/dev/null || true
    r0=$(find $SCR/prof_b$b -name '*.pt.trace.json*' | grep -E 'rank0|rank_0|TP0|_0\.' | head -1)
    [ -n "$r0" ] || r0=$(find $SCR/prof_b$b -name '*.pt.trace.json*' | sort | head -1)
    [ -n "$r0" ] && cp $r0 $TR/vllm_${LABEL}_b${b}_rank0.pt.trace.json.gz
    say "profile B=$b: $(grep -a '^B=' $RUN/bench_prof_b$b.log | tail -1 | cut -c1-200); files $(find $SCR/prof_b$b -name '*.pt.trace*' | wc -l); rank0 $r0"
  done
fi
say "done $RUN"
