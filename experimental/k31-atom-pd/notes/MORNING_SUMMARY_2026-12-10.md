# Morning summary 2026-12-10 (Kimi-K3.1 ATOM, TP8/DCP8 = vLLM's C=64 layout)

## Where we are
- Last full TP8/DCP8 P/D run (nightly stack, 12-10 01:46): 1,695 tok/s vs vLLM 2,740 at C=64 on 24 GPUs; the gap is the
  prefill queue (TTFT p50 13.7 vs 1.63 s) plus a slower decode step (ITL 10.8 vs 8.9 ms). Analysis:
  notes/TP8_DCP8_GAP_ANALYSIS_2026-12-10.md, profile notes/TP8_DCP8_PREFILL_PROFILE_AND_TUNING_2026-12-10.md.
- Overnight, every planned prefill/decode fix was implemented and validated on single nodes / a 2-node P/D (no 3-node
  run: the burst node was unusable, see below). Plan + validation tables: notes/TP8_DCP8_KERNEL_WORK_PLAN_2026-12-10.md.

## Measured (solo TP8/DCP8 prefill, 8K steps at 136K context; GSM8K = our 400-question check; InferenceX gate is 0.90)
| change | flag(s) | result | GSM8K | notes |
|---|---|---|---|---|
| MoE row-tail collectives in INT8 (aiter #9522) | ATOM_K3_ROW_TAIL_COMM=fly ATOM_K3_ROW_TAIL_FLY_LEVEL=int8 | 407.1 -> 377.4 ms (-7.3%) | 0.9925 | exact paths ~NCCL speed; shared-expert overlap: no gain |
| AttnRes on own rows | ATOM_K3_ROW_TAIL_LOCAL_ATTN_RES=1 | 372.4 -> 349.7 ms (-6.1%) | 0.985 | bit-identical by construction |
| router gate + latent down on own rows, ca gathers | ATOM_K3_ROW_TAIL_LOCAL_FRONT=1 ATOM_K3_ROW_TAIL_FLY_AG_CA=1 | 375.2 -> 356.7 ms (-4.9%) | 0.990 | |
| **stacked prefill r3 (all of the above)** | override c64-r3 | **375.7 -> 332.6 ms (-11.5%; -18.3% vs NCCL 407)** | 0.990 | step profiler on: 333.9 ms (free) |
| P/D finishing-step fix (2-node P/D, long-context tok/s) | ATOM_PD_PRODUCER_DEFER_OUTPUT=1 ATOM_REPLAYSSM_HOST_PREFILL_PARK=1 ATOM_KDA_HOST_CU_SEQLENS=1 | 13.8K -> 14.9K (+8.3%) | 0.995 | do NOT set ATOM_PD_DEFER_SYNC_SCHEDULE; defer alone +4.7/+6.0% under saturated load |
| mono decode under DCP8 P/D (decode r2b) | ATOM_K3_MONO_DCP_PD_DECODE=1 | step 22.2/25.9/28.6 -> 18.8/23.1/27.3 ms at B=4/8/12 (-15/-11/-5%) | 0.995 | fix: K1 reads bf16 f_b next to fp8 in_proj |
| row-shard off (alternative, not used) | ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD=1000000 | -5.4% | 0.990 | do not combine with the row-tail change |
| TP8 GEMM tables | TP8_GEMM=1 | ~0.1% prefill, 0.6% decode | | |
Root cause of the "finishing-step overhead": host syncs (undeferred K3 sampling, ReplaySSM nonzero 140 ms, KDA
cu_seqlens read-back 74-139 ms) + rank skew turning them into all-reduce waits; not the Mooncake send path
(notes/TP8_DCP8_PD_FINISH_OVERHEAD_2026-12-10.md).

## Trees (all on the rbrugaro-amd/ATOM fork; serving trees under src/)
- Prefill **r4** = r3 + P/D fixes: `infx/k31-tp8dcp8-prefill-r4` -> src/atom-k31-tp8-prefill-r4 (unit tests: 6,361 CPU passed, GPU
  tests passed; runs/20261210T1410Z_prefill-r4-unit). r3 = `infx/k31-tp8dcp8-prefill-r3` @b3c7230e6 (src/atom-k31-tp8-prefill-r3).
  Component branches: rowtail-comm-v3, router-local, attnres-local, pd-finish, step-prof; r2 = prefill-r2 b5c3ab699.
- Decode **r2b** = `infx/k31-tp8dcp8-decode-r2b` @509f876c2 -> src/atom-k31-tp8-decode-r2b (mono under DCP + #2980, #3622,
  #3628, #4226).
- aiter overlay src/aiter-qr-rs-ag (#8968 + #9522); TP8 GEMM tables src/gemm-k31-tp8dcp8-{prefill,decode}.

## Next 3-node run (R4 = everything validated)
```bash
cd /shared_nfs/rbrugaro/infx_k31_atom && PREFILL="<p-role>:<p-ip>" DECODE="<dA-role>:<dA-ip> <dB-role>:<dB-ip>" \
  R2=1 ROWTAIL_AITER=1 PREFILL_ATOM_SRC=$PWD/src/atom-k31-tp8-prefill-r4 DECODE_ATOM_SRC=$PWD/src/atom-k31-tp8-decode-r2b \
  OVERRIDE=$PWD/overrides/nightly-tp8dcp8-1p2d-c64-r4.yaml RUN_LABEL=k31-tp8dcp8-c64-r4 \
  setsid nohup bash driver/launch_tp8dcp8.sh > runs/launch_r4.log 2>&1 < /dev/null &
```
(GSM8K gate first by default; new nodes need driver/verify_node.sh and driver/prep_node.sh <role> 1 nightly1204, the arm
node also the router image infx-k31-atom-prefill:main-pp.) Expected (estimate, not measured): prefill ~-18% step and
+8% P/D throughput, decode -5..-15% step, plus the r2 cache/scheduling fixes -> around or above vLLM's 2,740 tok/s.

## Admin issues
- Burst node crsuse2-m2m-v3-157 (job 403776): cannot pull any image; /var/lib/containerd -> /mnt/m2m_nobackup/containerd
  lacks io.containerd.content.v1.content (root-owned; runs/R2_NOT_LAUNCHED.txt). The node was unusable for us.
- Login node root filesystem 100% full overnight (mostly other users' /tmp files); breaks tool output.
- Earlier: ionic_2 rail 235-078, NUMA-1 host memory registration on ionic VFs.

## Nodes
165 (job 402825) and 241 (job 402826) are idle and clean (docker ps empty). Not cancelled: job submission/cancellation
is left to the user (two sbatch --begin=2026-12-10T15:30:00 commands were suggested last night).
