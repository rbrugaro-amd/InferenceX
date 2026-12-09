# Kimi-K3.1 P/D: vLLM "mum" (InferenceX PR #5313) vs our ATOM stack (2026-12-04)

Sources. vLLM: `seungrokj/mum` is private (not reachable from here); its `mum-tracking-di` code is the vLLM inside
`vllm/vllm-openai-rocm:kimi-k31-278c367` (vLLM 0.0.0+g278c367a1d20, torch 2.13 / ROCm 10, amd_mori 1.2.3, umbp binaries),
extracted to `/shared_nfs/rbrugaro/infx_k31_atom/ext/vllm-kimi-k31-278c367/src/vllm` (paths below are relative to it).
Recipe: InferenceX PR #5313 (`git show pr-5313:inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik31/vllm/mi355x-fp4/agentx/disagg-variants.yaml`)
and its commit history. ATOM: our branch `infx/k31-dspark-ring-pd-nightly1204` (#4102 + our patches on nightly 73442a39).
No performance numbers for PR #5313 were visible to us (its sweep run 47059382670 was queued).

## 1. The C=48 point side by side

| | vLLM PR #5313 `override_1p3d_c48` | ATOM (ours, running) |
|---|---|---|
| Layout (32 GPUs) | 1P TP8/DCP8/EP8 + 3D TP8/DCP8 | 1P TP8/DCP8 + 2D TP8/DCP8 (3 nodes; target 1P3D/2P2D) |
| P/D transport | MoRIIO **WRITE**, KV allocated in a HIP-GEM pool (`use_dmabuf_kv`) | Mooncake RDMA, KV in a HIP-GEM pool (endpoints 0029 + Mooncake #5584) |
| CPU tier | **UMBP**: separate node-local C++ server per node (1.8 TB THP, prefaulted), master for cross-node routing; P and D both store (`kv_both`, `save_decode_cache`) | **LMCache** inside each prefill worker (200 GiB/rank), state tier carved from it; decode has none |
| Prefill | CUDA graphs (FULL_AND_PIECEWISE, token sizes 256-4096), mega-MoE, SP prefill, shortest-prefill-first + cache-aware admission | eager, standard MoE |
| Decode | max 5 seqs, 30 batched tokens, graphs 1-30, amd_kernels, ReplaySSM | max 16 seqs, graphs 1-16, ReplaySSM |
| Drafter | DSpark K=4, probabilistic draft + block verify, `KIMI_K3_FLYDSL_SWA_GQA` | DSpark K=4, ATOM lossless sampling (p/q ratio verify) |
| Caches | KV fp8, **indexer MXFP4**, KDA state fp32 | KV fp8, indexer fp8 (ATOM refuses fp4 for K3.1) |
| Router | vllm-router `kv_aware` | atomesh `dp_sticky` |
| Host prep | page caches dropped before every CPU-offload run (MI355X hook) | none (weights pre-read into page cache) |

## 2. Design differences that matter for us

1. **Where the recurrent (KDA) state lives.** vLLM keeps it as an "align"-mode page in the unified block pool, packed into the same
   block row as MLA + indexer (`model_executor/models/kimi_k3/common/dsa_cache.py:198-235`, `packed_dsa_block_size`). P/D moves the
   running-state block; offload stores the boundary pages core hands off and pins. ATOM keeps it in per-request slots published as
   slot regions, copied by the state tier per save.
2. **h(N-1) on the prefill.** vLLM's prefill drops the last prompt token for hybrid models; the decode recomputes it
   (`moriio/moriio_connector.py:1308-1349`, `:1098-1105`). The decode's first step therefore produces the aux hidden states for the
   drafter itself. ATOM transfers the full-prompt state and the producer writes the drafter context.
3. **Drafter KV.** vLLM: an ordinary paged sliding-window KV group in the shared pool (`v1/kv_cache_interface.py:950-959`),
   replicated over DCP, written in full by MoRIIO and stored by UMBP. ATOM (#4102): a per-request ring inside the KDA state slot,
   moved as slot regions (our patch) and by the state tier.
4. **Offload never blocks the step.** UMBP stores are submitted once per step and only polled (`umbp/connector.py:400-413`,
   `worker.py:192-221`); a stuck server call makes later calls fail fast (`umbp/runtime/standalone.py:236-240`), so a slow save turns
   into a cache miss. Our prefill instead waits ~165 s per step on state saves (R7 in the roadblocks note). **This is the most
   relevant difference for the current blocker.**
5. **CPU pool outside the worker.** UMBP's DRAM pool is owned by a separate server process (HIP-IPC into worker KV); vLLM's in-process
   offload buffer is `mmap` + `MADV_DONTFORK` + `MADV_HUGEPAGE` + prefault, pinned with `hipHostRegister` in <= 64 GiB chunks
   (`v1/simple_kv_offload/host_buffer.py:39-77`, `v1/kv_offload/cpu/gpu_worker.py:209-263`). The endpoints analysis flagged
   `fork()` invalidating a registered pool (MADV_DONTFORK untested) and kernel memory management as stall suspects; vLLM's design
   avoids both by construction. Their PR history also moved from HugeTLB reservations to THP and added `sync` + `drop_caches`
   (+ `compact_memory` in an intermediate version) before startup.
6. **Parallelism.** No pipeline parallelism anywhere on their K3.1 path: UMBP, mega-MoE, SP prefill, AKR and several features refuse
   PP > 1 (`umbp/connector.py:124-127`, `models/kimi_k3/amd/mega_moe.py:87-98`, `amd/sequence_parallel.py:765-768`). KDA with
   heterogeneous TP between P and D is refused (`moriio_connector.py:4847-4855`). So vLLM does not do the endpoints' PP8 prefill
   either; their prefill is TP8/DCP8 with graphs and mega-MoE.
7. **GPU memory.** Same GEM-pool idea as our 0029/#5584 port; the double counting is absorbed with `VLLM_ROCM_MEM_HEADROOM_GIB`
   (budget headroom + torch allocator cap), not by an accounting fix.

## 3. What we could adopt

| Idea from vLLM | Effort on ATOM | Why |
|---|---|---|
| Drop page caches (and optionally compact) before starting a CPU-tier run | trivial (driver) | removes the 1.5 TB pre-read page cache competing with 1.6 TiB pinned; matches what CI does |
| Smaller pinned pool (endpoints used 160 GiB/rank) | trivial | less memory pressure; to measure |
| Non-blocking state saves (poll, degrade to miss) | moderate (ATOM state tier) | directly addresses the 165 s steps |
| `MADV_DONTFORK` on the LMCache pool / pool outside the worker | moderate (LMCache) | the endpoints' fork hypothesis |
| Prefill CUDA graphs + mega-MoE + SP prefill | large | prefill is our bottleneck at 1P |
| h(N-1) prefill, decode recomputes the last token | large | removes producer-side drafter work and state at N |
| Decode-side CPU tier (UMBP `kv_both`) | large | decode reuse of agentic prefixes |

Detailed per-question notes with file:line references were collected in this session's review and can be expanded on request.
