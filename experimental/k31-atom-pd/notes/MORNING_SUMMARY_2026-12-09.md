# Morning summary 2026-12-09 (Kimi-K3.1 ATOM P/D on Spur, 24 GPUs = 1P PP8 + DP16/EP16 decode)

## Headline results (full optimisation stack, synthetic AL 3.363, AgentX 1 h)
| run | C | requests | output tok/s (per GPU) | TTFT p50 / p90 / mean | ITL p50 | prefix-cached |
|---|---|---|---|---|---|---|
| 12-08 06:07 baseline (Store, default split) | 64 | 5,476 | 1,521 (63) | 7.1 / 31.5 / 13.5 s | 21 ms | 81% |
| **12-08 23:17 full stack** | **64** | **7,119** | **1,952 (81)** | **2.98 / 9.6 / 4.55 s** | **18 ms** | **90.3%** |
| 12-09 00:43 full stack | 128 | 3,874 | 1,023 (43) | 120 / 453 / 173 s | 15 ms | 55.3% |
Runs: runs/20261208T2317Z_k31-fullstack-c64-1h, runs/20261209T0043Z_k31-fullstack-c128-1h (dashboard_final.png in each).
GSM8K gate through the full stack (real AL): 0.9925 (runs/20261208T2306Z_k31-fullstack-gate).

C=128 overloads the single PP8 prefill's caches (checkpoint store full, 1.73M KV blocks evicted -> 43% of prompt tokens
recomputed, prefill saturated). Sweet spot of this layout ~C=64-96; higher C needs a host tier (below) or 2P.

## CPU offload: root cause found (notes/CPU_OFFLOAD_OPTIONS_2026-12-09.md)
Default pinned host memory on ROCm is a movable userptr allocation; page migration under memory pressure stalls GPU
queues. One-node probes (8 x 96 GiB pinned, under pressure), 2 nodes:
- 235 default: NUMA-1 GPUs 5/7 copy stalls up to 33 s / 23 s, allocations 282-420 s. GTT: 0 ops > 1 s, max 1.6 ms.
- 078 default: GPUs 6/7 stalls up to 1.8 s (43 slow ops). GTT: clean.
Fix (no admin): `HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0`. A local host tier needs no NIC registration.
Next P/D experiment (E2): C=128 full stack + LMCache KV+state host tier on GTT memory on the prefill.

## Kernel / tuning work done tonight (all upstream-tracked in notes/UPSTREAM_TRACKER.md, rows 1-21)
Prefill: balanced PP split; G9 v1->v3_1 GEMM tables (v3 would crash 16K chunks; use v3_1); DSA dense HIP indexer;
Opus MLA + on-device MLA plan (fixed a pin bug found in serving); checkpoint demotion; conv1d tile 32x512 (-24% conv1d);
MoE `_ps` table + #8641 kernels + `_sp801` stage 2; bf16 prefill table (P4). Single-node prefill throughput
(100K prompts): 39.2K -> 54.3K tok/s at 8K chunks (+39%), 58.1K at 16K chunks (+7% more, needs v3_1).
Decode: MegaMoE v1-v3 (capacity 64, skip-empty, live-row rail, combine tail): per-layer 284 -> 146 us at light load;
D1 fusions (KDA f_a strided, fused ring prep 306 -> 19 us); D2/D3 decode GEMM tables.
Studied and not pursued (numbers in notes): one-pass MoE stage 1 (t192 -12.8% uniform but +31% skewed), MoE stage 2
(latency-bound), KDA chunk kernels, AttnRes (bandwidth-bound), P6 HtoD copies (not reproduced on 1 GPU).
Open aiter issue draft: CK a8w8 kernel corrupts rows for non-128-aligned M in 15873..16383 (src/gemm-k31-prefill/p7/).

## Ready to launch on the next 3-node allocation
`driver/launch_fullstack.sh` (PREFILL/DECODE env): GSM8K gate (real AL) then 1 h AgentX, override
overrides/endpoints-1p8-fullstack-1d16-dspark-c64.yaml with every validated piece (prefill overlay full2, G9 v3_1,
bf16 tables, MoE offsite_sp801, decode overlay d1 + aiter-d1-strided, MegaMoE v3, decode GEMM tables, all flags).
New since the C=64 run (validated per-kernel, not yet end-to-end): conv1d tiles, _sp801, D1 decode, D2/D3/P4 tables.
For C>=128 add the GTT host tier (E2). For the t192 decision run the routing capture (src/moe-k31-prefill/routing_capture).

## Site issues for the admins
- RDMA rail ionic_2 between nodes 235 and 078 down since ~19:45 UTC 12-08 (ib_write_bw error 12).
- Host memory registration on the ionic VFs: NUMA-1 never registers; NUMA-0 caps between 320 and 960 GiB
  (notes/STORE_OWNER_NUMA1_REGISTRATION_2026-12-08.md). Not needed if the host tier is local (GTT).
- Node 235 served a stale/corrupt page cache of the model on 12-08 (fixed by eviction; verify shards before runs).

## Reproducibility
Workspace git repo /shared_nfs/rbrugaro/infx_k31_atom (drivers, overrides, notes, overlay manifests, tables);
branch bundles in bundles/ (INDEX.md; refresh before relying on them — several branches gained commits after 00:36);
InferenceX recipe committed locally on rbrugaro/kimik31-atom-pd-agentx. No pushes.
