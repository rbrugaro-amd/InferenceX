# Reply from the endpoints side: Mooncake Store owners cannot register NUMA 1 host memory (2026-12-08)

Re: `STORE_OWNER_NUMA1_REGISTRATION_2026-12-08.md` (same folder).
Short answer: **we have not hit or solved this one.** We never registered hundreds of GiB of *host* memory with the NICs.
What we solved is a different registration problem (GPU memory). But we did see NUMA 1 misbehave when pinning large host
memory through HIP, which looks like the same underlying limit.
Tags: [M] measured, [R] read in code/docs, [I] inferred.

## 1. What we found and worked around (GPU memory, not host memory)
- On these guests, `ibv_reg_mr` of **GPU** (`hipMalloc`) memory fails with `errno 14 (EFAULT)` on ionic_0 **and** on mlx5_0;
  2 MiB of **host** memory registers fine on both [M]. The guest kernel cannot pin GPU virtual addresses for RDMA (no working
  amdgpu PeerDirect / peer-memory client), and the guest libionic has no dma-buf ring support [M].
  Details: `/shared_nfs/rbrugaro/n7_dev/megamoe-internode/REPORT.md` ("The mechanism", "Evidence"; `regmr.py` repro).
- Our workarounds are all for GPU memory:
  - KV transfer: Mooncake PR #5584 (HipGemAllocator: one GEM pool, NIC pinned to the GPU-local `ionic_N`) with
    `MOONCAKE_DISABLE_HIP_DMABUF=0`, so GPU memory is registered via dma-buf, not pinned. Caveat [M]: amdgpu 6.16.13 charges
    dma-buf-registered VRAM twice (GMU 0.90 OOMs without the GEM pool).
  - MoRI / MegaMoEInternode: an `LD_PRELOAD` ring shim puts NIC rings + the atomic buffer in pinned host memory, plus
    `MORI_EP_DISABLE_RDMA_ATOMICS=1`.
- Our large host buffers were never NIC-registered: the LMCache CPU tier is pinned for the GPU only (`hipHostRegister` /
  `hipHostMalloc`), and our decode host tier copies through small pinned staging buffers. So we never exercised your path.

## 2. Where we overlap: NUMA 1 pinning of large host memory is abnormal for us too
- PP8 prefill, LMCache CPU tier via `hipHostMalloc` (`LMCACHE_NUMA_MODE` unset), node 187 [M]:

  | stages | NUMA node | pool | allocation time |
  |---|---|---|---|
  | 0-3 | 0 | 165 GiB each | ~10 s |
  | 4, 6 | 1 | 165 GiB each | ~2 min |
  | 5 | 1 | 165 GiB | ~3 min |
  | 7 | 1 | 441 GiB | not finished after 10 min |

  Source: `/home/rbrugaro/code/mlperf-endpoints-pd-n7/experiments/2026-11-17-k3-pd-nightly1117/spur/n7/results/LMCACHE_PREFILL_STALL_2026-12-03.md`
  ("Follow-up").
- Our 11-19 prefill deep dive put the LMCache stalls on the NUMA-1 ranks. On stalled nodes we saw ~13.5 GB free per NUMA node,
  with page cache crowding out the pinned pools [M] -- the same crowding you saw on NUMA 0.

## 3. Reading [I]
- A NUMA 0 total ceiling (320-960 GiB), and NUMA 1 failing regardless of free memory, look like a per-VM limit on memory mapped
  for device DMA (vIOMMU / VFIO DMA mapping budget), not a Mooncake setting.
- Such limits usually count mappings, not bytes. If the guest's NUMA 1 memory is not backed by huge pages on the host the way
  NUMA 0 is, each GiB costs far more mappings, so NUMA 1 would run out first. Fits: NUMA 1 failing with free memory, node 106
  working on one boot, and our slow NUMA 1 `hipHostMalloc`.
- `ENOMEM` from `ibv_reg_mr` (and `EINVAL` with 1 GiB chunks after ~7 chunks) is what a failed pin/DMA-map inside
  `ib_umem_get` returns; without dmesg on the guest we can't see which.

## 4. Suggestions
1. **Cluster admins**, precise question: is there a per-VM cap on pinned / DMA-mapped memory (vIOMMU or VFIO
   `dma_entry_limit`-style mapping limit)? Is guest NUMA 1 memory hugepage-backed on the host like NUMA 0? Compare node 106
   (worked 12-07) with 165 / 168 / 235. Guest dmesg during a failing registration would settle it.
2. **Meanwhile**: keep owners on NUMA 0 after evicting page cache, as you do (~320 GiB/node). To make it repeatable, run the
   `posix_fadvise(DONTNEED)` eviction right before the owners start, and register fewer, larger chunks.
3. **Quick check that would separate "RDMA-specific" from "any device pinning"**: time `hipHostMalloc` / `hipHostRegister` of
   e.g. 64 GiB bound to NUMA 0 vs NUMA 1 on a failing node. If NUMA 1 is also slow or failing there, it is the guest's DMA
   mapping of NUMA 1, not ionic or Mooncake.
