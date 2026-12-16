#!/bin/bash
# High-B ABAB on one node: is the ATOM - vLLM decode step gap larger at the B the C=64 P/D decodes run at (ITL mode
# 10.25 vs 9.5 ms -> ~34.5 vs ~32 ms/step at golden AL 3.363, above the B=18 of the earlier ABAB)? Scored mode,
# AgentX chat, B 18/20/24 (B=20/24 reuse prompts 1-6: prompts_b20/b24 cycle the 18 picks). Hard stop $HARD_STOP (default 21:50).
B=/home/rbrugaro/code/InferenceX-k31v2/experimental/k31-atom/bench/decode
D=/shared_nfs/rbrugaro/infx_k31_atom_v2/scratch/agentx_real/chat; N=${NODE_TAG:-n045}; HARD_STOP=${HARD_STOP:-21:50}
IMG=rocm/mlperf-inference:infx-k31-atom-nightly_202612131458-rocm10.0-04f5ac13c
while [ -n "$(docker ps --format {{.Names}} | grep -v ^crusoe)" ]; do echo "$(date -u +%T) node busy: $(docker ps --format {{.Names}} | tr "\n" " ")"; sleep 60; done
echo "$(hostname) $IMG $(docker image inspect -f '{{.Id}}' $IMG)"
cp $B/run_matrix.sh /tmp/run_matrix_hib.sh; cp $B/vllm_bench.sh /tmp/vllm_bench_hib.sh
( sleep $(( $(date -d $HARD_STOP +%s) - $(date +%s) )); pkill -f '[r]un_matrix_hib'; pkill -f '[v]llm_bench_hib'; pkill -f '[d]ecode_bench.py'; docker rm -f infx-dbench0 infx-vllm-vbench ) &
atom() { ARMS=a1 COLD_B= PROMPTS=$D/prompts_b24.json PROMPTS_DIR=$D IMAGE=$IMG MAX_SEQS=24 MNBT=16384 WIN=20 SETTLE=3 BS="18 20 24" BENCH=$B \
  bash /tmp/run_matrix_hib.sh $B/matrix_hib.tsv hib_${N}_$1 || echo "atom $1 failed"; docker rm -f infx-dbench0 >/dev/null 2>&1; sleep 65; }
vllm() { SYNTH_AL=3.363 MAX_SEQS=24 PROMPTS=$D/prompts_b24.json PROMPTS_DIR=$D BS="18 20 24" WIN=25 PROF=0 \
  bash /tmp/vllm_bench_hib.sh hib_${N}_$1 || echo "vllm $1 failed"; docker rm -f infx-vllm-vbench >/dev/null 2>&1; sleep 65; }
atom a1; vllm v1; atom a2; vllm v2
docker rm -f infx-dbench0 infx-vllm-vbench >/dev/null 2>&1; echo CHAIN_HIB DONE
