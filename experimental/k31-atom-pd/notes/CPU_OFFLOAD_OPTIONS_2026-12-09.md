# A host (CPU) KV + KDA-state tier for the K3.1 ATOM PP8 prefill: options (2026-12-09)

Research only. No GPU was used. Login-node reads, git and WebFetch only.
Question: what keeps prefix reuse up at C=128, given that the C=128 full-stack run
(`runs/20261209T0043Z_k31-fullstack-c128-1h`) fell from 90% prefix-cached (C=64) to 55%?

Tags: [M] measured (ours or upstream, with source), [R] read in code or a recipe, [I] inferred.

## TL;DR

1. **Every competitor that holds reuse at high concurrency has a host tier that is local and pinned for the GPU, not for the NIC.** Some also add prefill capacity.
   - The SGLang MI355X 1P1D recipe (C=128/144) uses HiCache: 4x the GPU KV on the host, plus a KDA-state host pool at 5x, all in-process pinned pools.
     It sets `HSA_USERPTR_FOR_PAGED_MEM=0`, with the comment "registered pageable pools stall every GPU queue on page migration".
     Result (PR #4928): 21.1K tok/s/GPU and TTFT p50 3.7 s at C=128 on 16 GPUs.
   - vLLM AMD (#5313) uses UMBP, a node-local DRAM server, for its C≥48 points.
   - NVIDIA uses SGLang HiCache (96 GB/rank) and scales from 1 to 4 prefill workers as C grows.
   - None of them uses PP on the prefill.
2. **Likely root cause of our LMCache "minute-18" stall: it is the documented ROCm problem, not a NUMA problem.** [I, strong]
   - Pinned memory allocated by `hipHostRegister` (`LMCACHE_NUMA_MODE=auto`) or by default `hipHostMalloc` (NUMA unset) is a KFD *userptr* allocation, and its pages stay movable.
   - Any compaction, reclaim, khugepaged or NUMA migration of a single page makes KFD evict **all GPU queues** of the process until revalidation. That means freezes of 30-300 s.
   - The upstream reports match our stack exactly: MI350X/MI355X, amdgpu 6.16.13, kernel 6.8 (LMCache #5361, rocm-systems #15955).
   - NUMA auto vs unset only changes *when* the stall hits. Page-cache pressure explains why it depends on the node.
3. **The Mooncake Store failure is a different problem.** The VMs' ionic VFs cap NIC-registered host memory: NUMA 1 cannot be registered at all, and NUMA 0 stops at 320-960 GiB. A local CPU tier needs no NIC registration, so this does not need to be solved.
   - The 8x40 GiB Store then churned for two reasons:
     - Eviction is per object and does not know about prefixes or groups.
     - A PP8 hit needs 8 stage objects plus the KV chunks to all survive.
4. **The CPU tier we need is small.** Per stage, about 64 GiB of KV plus 32 GiB of state is enough.
   - KV is about 2.2 KB/token/stage. The C=128 working set is about 27-30M tokens, and the GPU pool holds 23.4M.
   - A checkpoint image is 33 MB per stage (44 MB on stage 7). That gives about 1000 images per 32 GiB, against about 170-250 parked sessions.
   - In total that is about 768 GiB per node, well under the GTT limit (about half of RAM).

**Top 3 options (detail in section 4)**
1. **Bring back the existing LMCache KV+state tier, in-process and local, on driver-owned GTT memory.**
   - Settings: `HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0`, `LMCACHE_NUMA_MODE` unset, 96 GiB per stage (64 KV + 32 state), page cache evicted before start, stall watchdog on.
   - Config only. Projected: about 85-90% prefix-cached and TTFT p50 in single-digit seconds at C=128.
   - **Validated on one node (section 6):** 28 min, 97.8% revisit reuse, 0 stalls, 0 failed loads. It also needs `ATOM_OFFLOAD_POOL_STAGE_WEIGHTS=1,1,1,1,1,1,1,1`.
2. **2P/1D16 (a second PP8 prefill node, with `dp_sticky` session routing).**
   - Halves each prefill's working set and doubles prefill compute. No code.
   - Costs +8 GPUs (32 instead of 24).
   - It is what the endpoints and NVIDIA do at high concurrency. It is also the fallback if option 1 still stalls.
3. **A native local host backend for ATOM's store-agnostic `kv_store` offload.**
   - In-process GTT pool, deterministic per-stage LRU with group eviction (a prefix is dropped on all stages at once), never blocks the step.
   - The state tier's checkpoint nomination (`_queue_offload_store`) plugs straight in.
   - Medium effort (about 2-3 days with tests). The upstreamable, LMCache-free version of option 1.

## 1. What the competitors do

| | SGLang MI355X 1P1D (in repo) | vLLM AMD #5313 (`pr/5313`) | NVIDIA GB300 Dynamo+SGLang (#5186, in repo) |
|---|---|---|---|
| Recipe | `inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/sglang/mi355x-fp4/agentx/disagg-variants.yaml`; `amd-master.yaml:1309` | `git show pr/5313:inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/vllm/mi355x-fp4/agentx/disagg-variants.yaml` (fetched as `refs/remotes/pr/5313`) | `.../kimik3.1/sglang/gb300-fp4/agentx/disagg-tp8-variants.yaml`; `nvidia-master.yaml:8338` |
| Cluster | `mi355x-amds` (3 TiB nodes; host hook drops page cache with sudo) | same | GB300 NVL72 |
| Prefill | 1 x TP8/DCP8, `schedule-policy: shortest-prefill-first`, chunk 16K | 1-2 x TP8/DCP8/EP, graphs, `scheduling-policy: shortest_prefill_first`, `cache-aware-prefill-admission` | 1-4 workers, TP8/DCP8/EP2 (2 nodes each), shortest-prefill-first |
| Host KV tier | HiCache, `hicache-ratio: 4.0` (host = 4x GPU KV), `write_back`; in-process pinned pools | **UMBP**: one `umbp_standalone_server` per node, `UMBP_DRAM_CAPACITY=1.799e12` (1.8 TB), THP, prefaulted, `UMBP_DRAM_NUMA_NODE=0,1`, `UMBP_DRAM_HOST_REGISTER=1`, `UMBP_DRAM_MAX_MR_BYTES=512 GiB`; prefill **and decode** store (`kv_both`, `save_decode_cache`) | HiCache `hicache-size: 96` (GB/rank, 384 GB per node), `write_back` |
| Hybrid (KDA) state | `mamba-radix-cache-strategy: extra_buffer`, `mamba-track-interval: 64`, `mamba-max-states-per-path: 1`, `mamba-full-memory-ratio: 0.65`; host state pool `SGLANG_HICACHE_MAMBA_HOST_RATIO=5` | `mamba-cache-mode: align`: the KDA state is a page in the unified block pool, so the KV offload also moves the states; fp32 | track interval 256, states-per-path 1, `mamba-full-memory-ratio: 1.2` (more GPU memory for states than for KV) |
| Pinning | `HSA_USERPTR_FOR_PAGED_MEM: '0'` (GTT), "190 GB of pinned host pools per GPU ... under the node's 1511 GiB GTT" | THP + prefault + `hipHostRegister` (≤511 GiB chunks in vLLM's own buffer: `v1/simple_kv_offload/host_buffer.py`, `worker.py:278-310`, `MADV_DONTFORK`); `sync; drop_caches` before start (`runners/srt-slurm/hooks/mi355x-amds/setup.sh`) | CUDA pinned |
| Copy path | GPU↔host local (kernels or DMA); no NIC | Server copies between its pool and worker HBM over **HIP IPC** (`umbp/runtime/standalone.py` docstring); NIC only for cross-node fetch (`UMBP_DISTRIBUTED_LOCAL_FIRST=1`, `CACHE_REMOTE_FETCHES=0`); saves only polled, never block the step | local |
| Router | sglang-router | vllm-router `kv_aware`, session TTL | Dynamo `router-mode: kv`, `router-host-cache-hit-weight: 1`, session affinity 14400 s |
| C reached | 128/144 on 16 GPUs: 21.1K / 21.4K tok/s/GPU, TTFT p50 3.67 / 3.75 s ([#4928](https://github.com/SemiAnalysisAI/InferenceX/pull/4928)) | c48 1P3D, c64 1P2D, c264 2P3D | c58 1P3D ... c224/c340 3P1D, c520 4P1D ([#5186](https://github.com/SemiAnalysisAI/InferenceX/pull/5186)) |

The vLLM single-node MI355X recipe (`single_node/.../kimik3.1/vllm/mi355x-fp4-mtp/agentic.yaml:56`) uses `SimpleCPUOffloadConnector` with `cpu_bytes_to_use_per_rank: 224875000000` and `THP_MEM_ALLOC_ENABLE=1`. The connector handles `MambaSpec` groups (`v1/simple_kv_offload/manager.py:367`).

**UMBP, what it is.** UMBP is MORI's "Unified Memory Buffer Pool" (`ROCm/mori/src/umbp`: `local/`, `distributed/`, `standalone/`).
- A per-node DRAM server owns the pool. Workers attach over a Unix socket, hand over IPC handles of their KV, and the server copies.
- A master routes cross-node gets.
- **Does it avoid NIC registration?**
  - For the local path, yes: GPU↔DRAM is a HIP copy.
  - The distributed mode does register the DRAM pool for MORI-IO RDMA [R: recipe env `UMBP_DRAM_MAX_MR_BYTES`, `MORI_IO_RDMA_NIC_IDX=0`, `MORI_IO_NUM_NICS_PER_TRANSFER=1`; I: we could not read the mori source here]. That evidently works on the `mi355x-amds` cluster, but our Spur VFs refuse it (see section 2b).
- It is not usable for us as is:
  - It is a vLLM connector.
  - It refuses PP>1 (`umbp/connector.py:124-127`, see `notes/VLLM_MUM_DI_VS_ATOM_2026-12-04.md`).
- The design ideas carry over: the pool lives outside the worker, a save never blocks the step, and the pool is prefaulted THP.

**Pattern across all three.** There is no PP prefill. The host tier is local and only pinned for the GPU. The hybrid state rides in the same tier with its own (larger) host pool. The router is session- or cache-aware. Prefill workers are scaled out at high C. All prefills use shortest-prefill-first, which is the analogue of our `cheap_first`.

## 2. Root causes of our failures

### 2a. LMCache CPU tier stalls (TP8 12-04 run; endpoints' PP8 prefills)

- Symptoms [M, ours and endpoints']:
  - NUMA auto: `Abandoned ... offload save(s) still deferred after 330s`.
  - NUMA unset: healthy for 18 min, then about 165 s per step waiting on state saves.
  - py-spy on wedged ranks: host threads in device syncs, waiting on the GPU.
  - Self-recovers minutes later. Depends on node state; page cache was crowding out free memory.
- The upstream explanation:
  - LMCache [#5361](https://github.com/LMCache/LMCache/issues/5361) / [#5591](https://github.com/LMCache/LMCache/pull/5591) (MI355X, ROCm 7.2.4) and ROCm [rocm-systems#15955](https://github.com/ROCm/rocm-systems/issues/15955) / [#14771](https://github.com/ROCm/rocm-systems/issues/14771) describe the mechanism.
  - Memory from `hipHostRegister`, and by default also from `hipHostMalloc` (libhsakmt allocates paged memory as userptr), stays movable.
  - When a page migrates, KFD evicts every user queue of the process and revalidates the BO while holding `mmap_lock`.
- Upstream measurements:
  - #5591: KFD evictions of 130-296 s under compaction with registered memory, 0 with GTT.
  - #15955: one 4 KiB page moved in a 132 GiB buffer stalled the GPU for about 4 s.
- Why both of our modes fail:
  - NUMA auto is `mmap+mbind+hipHostRegister`, which is movable.
  - NUMA unset is `hipHostMalloc`, which is also userptr unless `HSA_USERPTR_FOR_PAGED_MEM=0`.
  - The endpoints reply called the unset mode "driver-owned". Per #15955 that is only true with the env var, and our runs did not set it.
- Our slow allocations fit the same picture: 186 s vs 20 s for 64 GiB, and over 10 min for 441 GiB on NUMA 1.
  - Userptr allocation reclaims and compacts page cache on the bound node.
  - Upstream measured GTT at 2.4 s for 64 GiB and 47 s for 256 GiB, against 63 s and 300 s registered.
- Fixes available upstream:
  - **GTT:** `HSA_USERPTR_FOR_PAGED_MEM=0` (+ `HSA_SVM_FOR_PAGED_MEM=0`) with `hipHostMalloc`. This is what the SGLang MI355X recipe uses.
    - It is process-wide.
    - The cap is TTM `pages_limit`, about half of RAM.
    - Pages are not counted in RSS or the cgroup.
    - Pages land on the allocating GPU's NUMA node.
    - First CPU touch is slow (about 11 GB/s). GPU DMA writes are unaffected.
    - Not RDMA-registrable, which does not matter for a local tier.
    - It does not cover `hipHostRegister`.
  - **mlock:** `mlock2(MLOCK_ONFAULT)` + `vm.compact_unevictable_allowed=0` ([LMCache #5710](https://github.com/LMCache/LMCache/pull/5710), merged 2026-10-14, `--l1-mlock`, LMCache MP L1 only).
    - Needs a host sysctl, i.e. admin access on Spur.
    - It does not stop explicit or NUMA-balancing migration.
    - ATOM already has the same helper for Engram host tables (`atom/model_ops/engram/host_memory.py`: `hipHostMalloc` + `mlock2`).
- Still open: hypothesis 2 from the 12-04 note (the DSpark ring in the state image). If stalls remain with GTT, py-spy decides between the two.

### 2b. Mooncake Store CPU tier (the #3902 port)

- **NIC registration** [M, `STORE_OWNER_NUMA1_REGISTRATION_*`]:
  - Symptoms: `ibv_reg_mr` gives ENOMEM, or EINVAL with 1 GiB MRs. NUMA 1 fails whatever the free memory. NUMA 0 tops out between 320 and 960 GiB per node.
  - Most likely a per-VM vIOMMU/VFIO DMA-mapping budget on the crusoe guests [I]. That is an admin question.
  - Upstream offers nothing for SR-IOV ionic VFs. Registering GPU memory over dma-buf works (Mooncake #5584), but our tier is host memory.
  - **None of this is needed for a local tier.** Same-process GPU↔host copies never touch the NIC.
  - Mooncake can also skip the NIC on one host:
    - `MC_STORE_MEMCPY=1` local memcpy (fixed in [#5781](https://github.com/kvcache-ai/Mooncake/pull/5781)).
    - POSIX SHM transport `MC_FORCE_SHM` / `MC_STORE_USE_SHM_SEGMENT` ([#3918](https://github.com/kvcache-ai/Mooncake/pull/3918), [#4217](https://github.com/kvcache-ai/Mooncake/pull/4217)).
    - These need Mooncake newer than our 0.3.14. RFC #3828 (cited from #3918) reports the same "same-host prefill Store traffic forced over AINIC RDMA and failing under load".
- **Churn:**
  - Mooncake eviction is a global, lease-ordered, approximate LRU (`LeaseEvictionIndex`, watermark 0.90, `eviction_ratio` 0.05; [deployment guide](https://kvcache-ai.github.io/Mooncake/deployment/mooncake-store-deployment-guide.html), [issue #2430](https://github.com/kvcache-ai/Mooncake/issues/2430)). It knows nothing about segments or prefixes.
  - A K3.1 PP8 hit needs all 8 stage KV objects plus all 8 state images. With 8x40 GiB of pool and per-object eviction, the chance that all of them survive collapses.
  - An `exists()` in the lookup does not hold the lease up to the `get`, so loads failed with OBJECT_NOT_FOUND. The vLLM NVIDIA recipe works around this with `lookup_prefetch_limit` / `lookup_prefetch_ttl_s`.
  - Each failed load recomputed the whole prompt (R1: 98 failed loads, 4.4% of tokens).
- Related ATOM fixes, presumably in our tree: [#2433](https://github.com/ROCm/ATOM/pull/2433) (per-stage LMCache lookup servers, so every PP stage refreshes its LRU), [#2449](https://github.com/ROCm/ATOM/pull/2449), [#2668](https://github.com/ROCm/ATOM/pull/2668), [#3470](https://github.com/ROCm/ATOM/pull/3470). Our config defaults to all workers (`offload/config.py:453`).

### 2c. Why C=128 overflows without a tier [M, `runs/...c128-1h/dashboard_final_summary.md`, server.log]

- The prefill KV pool is 182,931 blocks per stage with 256 checkpoint slots (213,446 without), about 23.4M tokens.
  - Paged-hit fell to 63% (C=64: 94.8%) and 1.73M blocks were evicted (C=64: 0.25M).
  - The state store had 256 slots (33.0 MB per stage, 44.3 MB on stage 7; each slot costs about 119 KV blocks). Demote was on, yet 4,125 images were evicted.
  - So at C=128 **both** caches bind on the GPU. No GPU-only split fixes that: about 30M tokens of KV plus about 250 or more images would need about 35M tokens' worth of HBM.
- The decodes are nearly idle on KV: peak 22%, with 89% of the prompt already held on the decode. The cluster's spare HBM therefore sits on the wrong side.

## 3. Sizing of a local tier (per PP stage)

- KV: 17,280 B/token across the 24 MLA+indexer layers, so about 2.2 KB/token/stage.
  - 64 GiB holds about 31M tokens. With the GPU's 23.4M, that is about 2x the C=128 working set (C=64: at most 13.6M parked tokens; C=128 about 2x).
- State: 32 GiB / 33 MB is about 1000 images (about 760 on stage 7) against about 170-250 parked sessions. The existing `OFFLOAD_STATE_CPU_SIZE` is a reservation inside the LMCache size (#2668).
- Node total: 8 x 96 GiB = 768 GiB.
  - Fits GTT (about half of a 2.8 TB node; check `ttm pages_limit` / `mem_info_gtt_total`).
  - Stays well below the 200 GiB/rank plus 441 GiB stage 7 that the endpoints used.
- Traffic is trivial next to PCIe:
  - Saves: about 49K tok/s x 2.2 KB, about 110 MB/s per stage.
  - Loads: about 0.25 GB per resumed request per stage.

## 4. Options, ranked

| # | Option | Effort | Expected effect at C=128 | Risk | Upstream |
|---|---|---|---|---|---|
| 1 | **LMCache in-process tier on GTT** (existing `lmcache_offload` + K3 state tier). Settings: `HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0`, `LMCACHE_NUMA_MODE` unset, `LMCACHE_MAX_LOCAL_CPU_SIZE=96`, `OFFLOAD_STATE_CPU_SIZE=32`, page cache evicted (`posix_fadvise DONTNEED` of model shards and image tars) after weight load, stall watchdog. Keep demote, slots 256. | Config + driver, about half a day | Prefix-cached 55% → about 85-90%; computed 43% → about 8-12% of prompt; prefill leaves saturation; TTFT p50 120 s → about 3-8 s; output decode-bound (est. 2.5-3.5K tok/s) [I, from the C=64 run and the section 3 sizing] | Medium. (a) the GTT hypothesis may be wrong (stalls from the ring/state path); (b) the env var is process-wide: verify the Mooncake P/D producer still registers (it registers HBM by dma-buf; SGLang MI355X runs Mooncake P/D with the same env); (c) K3.1 PP8 + DSpark ring + LMCache is an untested combination (GSM8K gate); (d) GTT cap / NUMA placement | Recipe-level; an ATOM doc note ("set HSA_USERPTR_FOR_PAGED_MEM=0 for CPU tiers on ROCm") is a cheap upstream PR |
| 2 | **2P/1D16**: two PP8 prefills, `dp_sticky` per session | Driver/nodes only (4 nodes) | Each prefill sees about C=64 (90% cached, TTFT p50 about 3 s at C=64). Output about 2x the C=128 1P run if the decodes keep up (they peak at ≤8 seqs/rank at C=64). tok/s/GPU about 2.5-3x today's C=128 (1,023/24 = 43 → est. ≥100) | Low. Endpoints' layout; needs 32 GPUs; router must keep sessions sticky across 2 prefills | n/a |
| 3 | **Native local host backend for `atom/kv_transfer/offload/kv_store`** (store-agnostic: `client.py` protocol `register/exists/put/get`). In-process GTT pool per stage (Engram's `host_memory.py` helpers), LRU keyed on the prefix *group* (all chunks + state of a prefix on every stage evict together, order agreed through the scheduler), save never blocks (poll, a miss on stall), lookup pins until load | About 2-3 days + tests | Same as #1, without the LMCache dependency and with deterministic all-stage eviction | Medium (new code on the PP8 path) | High: a generic "local CPU tier" for ATOM hybrids; solves #2433/#2449-type PP inconsistencies by construction |
| 4 | **bf16 checkpoint images** (store the fp32 KDA state as bf16 in the GPU checkpoint store and the CPU tier; upcast on restore) | About 1 day (`page_unit_checkpoint` image codec + flag) | 2x slots for the same KV cost (256 → 512 at 30.5k blocks), or the same slots for half the cost; alone it fixes the checkpoint half, not the KV half | Accuracy: rounds the recurrent state once per resumed turn. vLLM and SGLang both keep fp32 for K3.1. Needs GSM8K + long-context eval | Medium |
| 5 | **Mooncake Store, local**: in-process segments per stage + `MC_STORE_MEMCPY=1` / SHM transport, no NIC; bigger pools; lookup-to-get lease hold; group-aware eviction upstream | Mooncake upgrade + port, several days | Like #1 if it works | High: Mooncake newer than 0.3.14 in the endpoints image; EFA reports a hang on the memcpy put path (Mooncake #5110); eviction is still per object | Partly (eviction RFC) |
| 6 | **Decode-side piggyback prefill** (conditional disaggregation). Turns whose prefix the decode holds (89%) prefill their new tokens on the decode, inside the MegaMoE token capacity already paid for (128/rank, about 40 used) | Large | Removes most prefill recompute; TTFT about 1-2 s for small suffixes | High: ATOM decode path, ITL impact | Dynamo has conditional disagg |
| 7 | GPU-only re-split (slots vs KV) / cheap_first | Config (already coded) | cheap_first cuts the queueing of small turns (open-loop model: -7 s mean at C=64); no fix for capacity at C=128 | Low | already in branch |

Not recommended:
- UMBP port: vLLM-only, refuses PP, and NIC-registers its pool.
- NUMA-1 NIC registration work: an admin issue, and not needed for a local tier.
- More Mooncake owners at 8x40 GiB.

Admin asks (cheap, they help #1 and #3):
- Report `kernel.numa_balancing`, `vm.compact_unevictable_allowed`, `vm.compaction_proactiveness` and THP `defrag` on the Spur guests. The probe below records them.
- Would they set `numa_balancing=0` and `compact_unevictable_allowed=0` (the mlock route)?
- Per-VM DMA-map budget for the VF registration issue.

## 5. Concrete experiments

### E1: one node, under 1 h, no model. Does GTT pinning remove the stalls?

Scripts (new): `scratch/cpu_offload/run_probe.sh` and `scratch/cpu_offload/pinned_stall_probe.py`.

**Setup**
- 8 processes, one per GPU (CPU-bound to the GPU's NUMA node). Each `hipHostMalloc`s 96 GiB and fills it by DMA.
- Then, for 20 min, each moves 32 MiB (checkpoint-sized) D2H and H2D every 20 ms, plus a tiny `hipMemsetAsync` (is the GPU queue alive?).
- Meanwhile it creates unprivileged memory pressure:
  - THP anonymous churn of 25% of MemAvailable, held 30 s per cycle.
  - Optional page-cache growth with `MODEL_DIR=<weights>`.
- Two arms: `gtt` (`HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0`) and `default`.
- It records allocation and fill time, p99/max per operation, operations over 100 ms and over 1 s, and VmRSS/VmPin.
- It snapshots `numa_balancing`, compaction sysctls, THP, TTM/GTT limits, per-node MemFree, and `/proc/vmstat` compact_*/numa_*/pgmigrate_* before, after allocation, and after the run.

**Command** (inside the ATOM prefill image with `--device /dev/kfd --device /dev/dri --ulimit memlock=-1`; MINUTES=20 gives about 45 min for both arms):

```bash
MINUTES=20 GIB=96 MODEL_DIR=/path/to/Kimi-K3.1-Pro \
  bash /shared_nfs/rbrugaro/infx_k31_atom/scratch/cpu_offload/run_probe.sh \
  /shared_nfs/rbrugaro/infx_k31_atom/runs/$(date -u +%Y%m%dT%H%MZ)_pinned-stall-probe
```

**Pass (go for E2)**
- `gtt`: allocation under 60 s per GPU, 0 operations over 1 s, memset max under 100 ms.
- `default`: any multi-second gap, or slow or erratic allocation. This confirms the mechanism.

**Also read**
- Whether `gtt` pages land on the GPU's node (numastat, `.allocated.host.txt`).
- `mem_info_gtt_total`, to confirm the cap is above 768 GiB.
- If `default` shows no stalls in 20 min, the mechanism is not proven but `gtt` is still the safer choice. Rerun with `MODEL_DIR` set and a larger `PRESSURE_GIB`.

### E2: P/D at C=128, 1 h. The full-stack C=128 run plus the GTT LMCache tier on the PP8 prefill

**Base:** `runs/20261209T0043Z_k31-fullstack-c128-1h/local_override.yaml`, which has demote on, `ATOM_PP_STATE_CHECKPOINT_SLOTS=256` and max-num-seqs 128. Change one thing: the prefill tier.

**Prefill changes**
- `extra-kv-connectors`: `lmcache_offload` back under `multi` with the Mooncake producer, as in the 12-04 runs.
- Env:
  - `HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0`
  - `LMCACHE_NUMA_MODE` **unset**, `ATOM_NUMA_BIND=1`
  - `LMCACHE_MAX_LOCAL_CPU_SIZE=96`, `OFFLOAD_STATE_CPU_SIZE=32`
  - `LMCACHE_CHUNK_SIZE=1024`, `OFFLOAD_MAX_PENDING_SAVES=64`
- Driver:
  - After the weights load, `posix_fadvise(DONTNEED)` the model shards and image tars (as in the owner probes).
  - Snapshot `/proc/vmstat` and `mem_info_gtt_used` every 30 s.
  - Run a copy of the endpoints' `stallprobe.py` / `stall_watch.sh` from `/shared_nfs/rbrugaro/n7_dev/dp16ep16/kit/` (copy it, don't edit it in place) as the pre-client gate and runtime watchdog.

**Arm checks (before the client)**
- 8 "state tier up" lines.
- Producer handshake OK: the GTT env must not break Mooncake registration. If it does, find which buffer is a host pin and move it off `hipHostMalloc`.
- GSM8K ≥ 0.97 through P/D (the first K3.1 PP8 + ring + LMCache run).

**Gates (measured hour)**
- None of these lines: `Abandoned ... offload save`, `reported stored, but its units were reclaimed`, or a scheduler gap over 10 s.
- State offload: loads completed ≫ failed.
- Prefix-cached at first schedule ≥ 80%.
- TTFT p50 ≤ 10 s.
- Prefill waiting ≤ about 30.

**If it stalls anyway**
- py-spy every prefill worker during the gap.
- If the stall is in compute syncs while pinned pages migrate, it is still memory: ask the admins for mlock + sysctl.
- If it is in the state-tier copy path, that points to the ring/state code.
- Fallback: E3.

**Second step (if E2 passes):** `ATOM_PP_STATE_CHECKPOINT_SLOTS=128`, which returns about 15k KV blocks per stage because evicted images now spill to the CPU tier, plus `ATOM_PREFILL_ORDER=cheap_first ATOM_PREFILL_MAX_BYPASS_S=120`.

### E3: fallback without host memory. 2P/1D16 at C=128

Same full stack, two PP8 prefill nodes, atomesh `dp_sticky` for prefill, 1 x DP16 decode.
Gates: each prefill ≥ 85% prefix-cached, TTFT p50 ≤ 5 s. Compare tok/s/GPU over 32 GPUs with E2 over 24.

## Sources

- InferenceX: [#5313](https://github.com/SemiAnalysisAI/InferenceX/pull/5313) (recipe read from `refs/remotes/pr/5313`), [#4928](https://github.com/SemiAnalysisAI/InferenceX/pull/4928), [#5186](https://github.com/SemiAnalysisAI/InferenceX/pull/5186); recipes listed in section 1.
- vLLM K3.1 image source: `/shared_nfs/rbrugaro/infx_k31_atom/ext/vllm-kimi-k31-278c367/src/vllm` (`distributed/kv_transfer/kv_connector/v1/umbp/`, `v1/simple_kv_offload/`).
- LMCache: [#5361](https://github.com/LMCache/LMCache/issues/5361), [#5591](https://github.com/LMCache/LMCache/pull/5591), [#5710](https://github.com/LMCache/LMCache/pull/5710), [#4018](https://github.com/LMCache/LMCache/pull/4018), [RFC #6997](https://github.com/LMCache/LMCache/issues/6997).
- ROCm: [rocm-systems#15955](https://github.com/ROCm/rocm-systems/issues/15955), [#14771](https://github.com/ROCm/rocm-systems/issues/14771); ATOM [#2433](https://github.com/ROCm/ATOM/pull/2433), [#2449](https://github.com/ROCm/ATOM/pull/2449), [#2516](https://github.com/ROCm/ATOM/pull/2516), [#2668](https://github.com/ROCm/ATOM/pull/2668), [#3470](https://github.com/ROCm/ATOM/pull/3470); [ROCm/mori src/umbp](https://github.com/ROCm/mori/tree/main/src/umbp).
- Mooncake: [deployment guide](https://kvcache-ai.github.io/Mooncake/deployment/mooncake-store-deployment-guide.html), [#2430](https://github.com/kvcache-ai/Mooncake/issues/2430), [#2744](https://github.com/kvcache-ai/Mooncake/pull/2744), [#3918](https://github.com/kvcache-ai/Mooncake/pull/3918), [#4217](https://github.com/kvcache-ai/Mooncake/pull/4217), [#5110](https://github.com/kvcache-ai/Mooncake/issues/5110), [#5781](https://github.com/kvcache-ai/Mooncake/pull/5781).
- SGLang: [HiCache best practices](https://docs.sglang.io/docs/advanced_features/hicache_best_practices), [#42443](https://github.com/sgl-project/sglang/pull/42443) (the host Mamba pool is undersized when split by device bytes; the same failure as our checkpoint store).
- Ours: `notes/PREFIX_REUSE_AND_SCHEDULING_2026-12-08.md`, `notes/PREFILL_STATE_OFFLOAD_SLOWDOWN_*`, `notes/STORE_OWNER_NUMA1_REGISTRATION_*`, `notes/STORE_PORT_EP_PREFILL_2026-12-08.md`, `notes/EVENING_2026-12-08.md`, `notes/VLLM_MUM_DI_VS_ATOM_2026-12-04.md`.

## 6. Results (2026-12-09 07:33-09:12, node 235): E1 confirmed, E2 single-node passes

E1 (coordinator's runs `runs/20261209T0253Z_pinned-stall-probe-235`, `..._078`):
- Default pinning: NUMA-1 GPUs stalled for up to 33 s.
- GTT (`HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0`): 0 ops over 1 s.
- Node 078 behaved the same way.

E2 single-node run: `runs/20261209T0715Z_e2-gtt-lmcache-235` (`E2_LOG`; per arm: `plan.json`, `init_facts.txt`, `end_facts.txt`, `analysis.json`, `client/`, `prefill0/{server.log,hostmem.log,stalls/}`).

**Setup**
- Scripts: `scratch/cpu_offload/{e2_plan.py,e2_run.sh,e2_run2.sh,reuse_client.py,watch.sh,e2_analyze.py}`.
- Server: one standalone PP8 prefill, built from item 1's `pd_plan.json`.
  - Full stack: overlay `dspark-full2`, GEMM v3_1 + bf16, MoE offsite_sp801, balanced split, DSA/Opus/MLA-plan/conv1d-tile flags, demote.
  - Prefix caching on.
  - KV connector: `multi[Mooncake kv_producer, lmcache_offload]`.
- Memory: GTT env set, `LMCACHE_NUMA_MODE` unset, `LMCACHE_MAX_LOCAL_CPU_SIZE=96`, `OFFLOAD_STATE_CPU_SIZE=32`.
- To force spills within minutes, the GPU caches were shrunk on purpose:
  - GMU 0.85: 112,823 KV blocks, i.e. 14.4M tokens.
  - 64 checkpoint slots.
- Page cache of the model shards and image tars evicted with `posix_fadvise` once the server was up.
- Watchdog every 10 s. py-spy is in neither the image nor on the host, so stack dumps were not possible; no stall triggered one.
- Workload (`reuse_client.py`), the same for every arm:
  - 184 sessions, each with a private 102,400-token base. Each turn adds 2,048 tokens; `max_tokens` 1; 16 requests in flight.
  - Requests go round-robin over the sessions. The working set (18.8M tokens at pass 0, growing every pass) is larger than the GPU pool, and 184 sessions are more than the 64 checkpoint slots.
  - So every revisit must come from the CPU tier, for both the KV and the KDA state, or be recomputed.

| Arm | Duration | Requests | Revisit cached at first schedule | Revisit latency (cold pass 0) | CPU-tier loads | Failures / stalls |
|---|---|---|---|---|---|---|
| **tier2** (equal 96 GiB/stage) | 28 min (37 passes) | 6,961 | **97.8%** (pass 1-37: 97.1 → 98.3%, the per-turn ceiling) | **2.2-3.7 s** (32 s) | 6,777 request loads (54,216 stage loads, all `status=ok`); state 6,777/6,777, 0 failed | 0 abandoned saves, 0 `Timeout occurred for rank`, 0 `units were reclaimed`, 0 failed KV loads, 0 tracebacks; one 21 s pause at the first CPU restores (see below) |
| tier (first try, default pool split) | 28 min (17 passes) | 3,231 | 97.1-97.6% for passes 1-12, then collapsed (pass 13: 94%, 14: 84%, 15: 45%, 16: 12%) | 2.5-2.8 s, then 21-34 s from pass 15 (28 s) | 3,078 state loads OK, 29 failed; 29 `Offload KV load failed` | No stalls; longest completion gap 3.1 s |
| **notier** (Mooncake producer only, same GMU/slots) | 13 min (2.3 passes) | 429 | **0.0%** | 30-31 s (29 s) | none | none |

**Throughput.** With the tier, a revisit costs only its 2K new tokens plus about 100 ms of loads per stage: 248 requests/min against 32/min without the tier, i.e. **7.8x**.

**Reading**
1. **The stall did not reproduce under real compaction pressure.**
   - During the tier arms the kernel kept compacting and migrating: `compact_stall` +61K, `pgmigrate_success` +4.8M pages over tier2.
   - Meanwhile the GPU never stalled, and saves and loads stayed in the tens of milliseconds. LMCache reported 5.5-7.2 GB/s per stage load, about 30 ms for 101K tokens.
   - Both tier arms ran past minute 18 (28 min each, about 56 min of tier load in total). This matches E1: driver-owned GTT pages cannot be migrated, so KFD has no reason to evict the queues.
2. **The Mooncake producer initialises fine under the GTT env.**
   - All 8 stages logged `Mooncake KV registration complete: role=PRODUCER ... num_blocks=112823`, and `batch_register_memory OK`.
   - The write listeners bound on 6301-6308.
   - It registers HBM through dma-buf and the GEM pool, which the env does not touch.
   - Plain requests (no `kv_transfer_params`) are served locally, so producer + LMCache ran together in every tier arm.
   - Not tested: an actual P->D transfer, because there was no decode.
3. **The first tier arm collapsed for a sizing reason, not a stall.**
   - `ATOM_OFFLOAD_POOL_SCALE=bytes` (inherited from the endpoints env) split the 768 GiB as 55 GiB on each of stages 0-6 and 382 GiB on stage 7. Its per-stage bytes/token estimate counts the drafter pages that `OFFLOAD_SKIP_DRAFT_PAGES=1` never stores; the measured chunk size is 2.16 KB/token on every stage, stage 7 included.
   - The K3 state images share that pool (`state tier up ... sharing the paged-KV CPU pool, max_state_entries=999`, 31.4 MiB each).
   - Stages 0-6 therefore overflowed once the KV working set passed about 23M tokens (pass 13). LMCache logged `Failed to allocate memory block of size 32956416`, state images were lost, `skip_per_req_cache_state_boundary` rose, and revisits recomputed from 0.
   - Fix used for tier2: `ATOM_OFFLOAD_POOL_STAGE_WEIGHTS=1,1,1,1,1,1,1,1`, i.e. 96 GiB on every stage.
   - **Any K3.1 PP8 LMCache recipe needs equal weights (or `ATOM_OFFLOAD_POOL_SCALE=layers`), and per-stage size must cover KV + about 999 x 31-42 MiB of images.** Worth an upstream fix: make the bytes estimate honour `OFFLOAD_SKIP_DRAFT_PAGES`.
4. **One 21 s pause at the first CPU restores** (tier2, 08:28:22-08:28:44, the pass-0 to pass-1 transition).
   - 15 requests were parked, 1 was running, there was about 1 load line every 2 s, and prompt throughput was 0 for one stat interval. It then ran at full speed for 36 more passes with a longest completion gap of about 3 s.
   - Tier run 1 did not show it. Its first restores happened earlier, during the mis-sized client start (`client.bad_argv`).
   - So it looks like a one-time warm-up of the restore path (first state restore / first H2D from GTT), not the userptr stall.
   - For P/D: add a restore warm-up (one revisit of a probe session) to the pre-client gate. Under a strict ">10 s gap" gate this is the only exception.
5. **GTT headroom is the new limit to watch.**
   - card0's `mem_info_gtt_used` reached 1.27 TB of the 1.477 TB GTT cap. About 445 GB of that was already in use before LMCache allocated anything: during weight load, the pinned staging buffers (now GTT because of the env) are not released. LMCache added 768 GiB on top.
   - So about 200 GB is left. Do not raise the tier above 96 GiB/stage without first freeing the loader's pinned buffers (e.g. `torch.cuda.empty_host_cache()` after load) or making the env apply only to the LMCache allocation.
   - GTT is not visible in RSS or the cgroup. Node 0/1 MemFree stayed at 300-700 GB.

**Next (P/D, E2 proper).** Re-render the C=128 full-stack config with the tier2 prefill settings:
- `multi[mooncake producer, lmcache_offload]`, GTT env, `LMCACHE_NUMA_MODE` unset, 96 GiB/stage with equal stage weights, `OFFLOAD_STATE_CPU_SIZE=32`.
- Keep GMU 0.95 and the C=128 slot count, so the GPU tier stays at full size.
- Add a restore warm-up to the pre-client gate.
- Gates as in section 5. Also check one real P->D transfer under the GTT env, i.e. GSM8K through P/D.
