#!/bin/bash
# al_gate.sh <run_dir> <server_url> <metrics_urls> [draft_tokens]: on a node, against a running server. InferenceX's
# report-only speculative acceptance gate (infx.bench al-gate): the 80 SPEED-Bench coding prompts the golden K3.1 DSpark
# curve was measured on, thinking on, its recorded sampling; real AL from ATOM's own counters -> run_dir/al_gate/.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
RUN_DIR=$1; URL=$2; METRICS=$3; T=${4:-4}
OUT=$RUN_DIR/al_gate; mkdir -p $OUT $NODE_SCRATCH/agentx-runtime
export AL_GATE=true AL_GATE_CURVE=kimi-k3.1-pro__dspark__kimi-k3.1-pro-dspark__probabilistic-block AL_GATE_DRAFT_TOKENS=$T \
  AL_GATE_DATASET=$W/al_gate/al_gate_dataset/speedbench_coding.jsonl AL_GATE_OUTPUT_DIR=$OUT THINKING_MODE=thinking_on \
  RESULT_FILENAME=$(basename $RUN_DIR) MODEL=$MODEL_PATH SERVED_MODEL_NAME=moonshotai/Kimi-K3.1-Pro FRAMEWORK=atom \
  AIPERF_SERVER_URL=$URL AIPERF_SERVER_METRICS_URLS=$METRICS AIPERF_RUNTIME_DIR=$NODE_SCRATCH/agentx-runtime \
  HF_HOME=$W/hf-home RESULT_DIR=$OUT AL_GATE_TIMEOUT_S=${AL_GATE_TIMEOUT_S:-2400}
echo "$(date -u +%T) al_gate: $URL metrics $METRICS T=$T"
cd $INFX_REPO && bash benchmarks/srt_al_gate.sh > $OUT/gate.log 2>&1
grep "AL gate result" $OUT/gate.log || tail -20 $OUT/gate.log
