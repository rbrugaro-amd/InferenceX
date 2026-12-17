#!/bin/bash
# chain_bsweep.sh atom|vllm: unprofiled decode step at B = 16..22 on this node. Hard stop 03:22.
E=$1; B=/home/rbrugaro/code/InferenceX-k31v2/experimental/k31-atom/bench/decode
D=/shared_nfs/rbrugaro/infx_k31_atom_v2/scratch/agentx_real/chat; N=${NODE_TAG}
IMG=rocm/mlperf-inference:infx-k31-atom-nightly_202612131458-rocm10.0-04f5ac13c
while [ -n "$(docker ps --format {{.Names}} | grep -v ^crusoe)" ]; do sleep 20; done
( sleep $(( $(date -d 03:22 +%s) - $(date +%s) )); docker rm -f infx-dbench0 infx-vllm-vbench ) &
if [ $E = atom ]; then
  ARMS=s1 PROMPTS=$D/prompts_b24.json PROMPTS_DIR=$D IMAGE=$IMG MAX_SEQS=24 MNBT=16384 WIN=15 SETTLE=3 BENCH=$B \
    bash $B/run_matrix.sh $B/matrix_bsweep.tsv bsweep_${N} || echo "atom failed"
else
  SYNTH_AL=3.363 MAX_SEQS=24 PROMPTS=$D/prompts_b24.json PROMPTS_DIR=$D BS="16 17 18 19 20 21 22" WIN=15 PROF=0 \
    bash $B/vllm_bench.sh bsweep_${N} || echo "vllm failed"
fi
docker rm -f infx-dbench0 infx-vllm-vbench >/dev/null 2>&1; echo CHAIN_BSWEEP DONE
