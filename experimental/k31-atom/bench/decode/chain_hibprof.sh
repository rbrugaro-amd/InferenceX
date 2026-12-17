#!/bin/bash
# chain_hibprof.sh atom|vllm: one profiled arm at B=18/20 on this node (AgentX chat prompts, scored mode); traces to
# $WS/traces/hibprof_<engine>_<node>_b<B>_rank0.pt.trace.json.gz. Hard stop 03:20.
E=$1; B=/home/rbrugaro/code/InferenceX-k31v2/experimental/k31-atom/bench/decode
D=/shared_nfs/rbrugaro/infx_k31_atom_v2/scratch/agentx_real/chat; T=/shared_nfs/rbrugaro/infx_k31_atom_v2/traces; N=${NODE_TAG}
IMG=rocm/mlperf-inference:infx-k31-atom-nightly_202612131458-rocm10.0-04f5ac13c
while [ -n "$(docker ps --format {{.Names}} | grep -v ^crusoe)" ]; do sleep 20; done
( sleep $(( $(date -d 03:20 +%s) - $(date +%s) )); docker rm -f infx-dbench0 infx-vllm-vbench ) &
P=/mnt/m2m_nobackup/rbrugaro/infx_k31_v2/dprof/hibprof; mkdir -p $P; rm -rf $P/*
if [ $E = atom ]; then
  ARMS=p1 PROMPTS=$D/prompts_b20.json PROMPTS_DIR=$D IMAGE=$IMG MAX_SEQS=20 MNBT=16384 WIN=15 SETTLE=3 PROF_WIN=2 BENCH=$B \
    bash $B/run_matrix.sh $B/matrix_hibprof.tsv hibprof_${N} || echo "atom failed"
  for f in $(ls $P/rank_0/*.pt.trace.json.gz 2>/dev/null | sort); do cp $f $T/hibprof_atom_${N}_$(basename $f); done
else
  SYNTH_AL=3.363 MAX_SEQS=20 PROMPTS=$D/prompts_b20.json PROMPTS_DIR=$D BS="18 20" PROF_BS="18 20" WIN=15 PROF=1 \
    bash $B/vllm_bench.sh hibprof_${N} || echo "vllm failed"
fi
docker rm -f infx-dbench0 infx-vllm-vbench >/dev/null 2>&1; echo CHAIN_HIBPROF DONE
