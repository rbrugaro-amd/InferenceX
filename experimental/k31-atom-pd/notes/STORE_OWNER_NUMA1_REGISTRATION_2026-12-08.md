# Mooncake Store owners cannot register NUMA 1 host memory on the Spur MI355X VFs (2026-12-08)

## Setup
- Spur MI355X VMs (crusoe kernel 6.8.12-322, amdgpu 6.16.13, ionic / ionic_rdma 26.08.17.001, NIC fw 1.117.5-a-196,
  8 ionic VFs `ionic_0..7`; `ibv_devinfo`: max_mr 16383, max_mr_size unlimited). ionic_0-3 sit with NUMA 0, ionic_4-7
  with NUMA 1. Each node: 2 NUMA nodes x ~1.4 TB, no ZONE_MOVABLE.
- Mooncake Store CPU tier for the ATOM prefill: one `mooncake_master` + one `mooncake_client` owner per NIC
  (`--protocol=rdma --device_names=ionic_i --global_segment_size=<GiB> --local_buffer_size=0`), each owner run with
  `numa_exec.py <node>` (memory bound to a NUMA node), image `rocm/atom-dev:nightly_202612071510` (Mooncake 0.3.14,
  git 206d6340), env `MC_NUM_QP_PER_EP=1 MC_GID_INDEX=1 GLIBC_TUNABLES=glibc.malloc.hugetlb=1 MC_MAX_MR_SIZE=64GiB`,
  `ulimit -l unlimited`, `--ulimit memlock=-1`, docker without --privileged (the cluster's authz plugin denies it).
- Scripts: `/shared_nfs/rbrugaro/infx_k31_atom/driver/store/store_pp8_run.sh` (STAGES="store"),
  probe: `/shared_nfs/rbrugaro/infx_k31_atom/driver/store/owner_probe.sh <out> <GiB> <numa> [evict]`
  (one master + 4 owners on ionic_0-3 or ionic_4-7, `NICS=` overrides the NIC set).

## Symptom
The owner allocates a THP buffer, splits it into MRs (4 GiB, or 1 GiB with MC_MAX_MR_SIZE=1GiB) and registers them;
registration fails after a few chunks:
```
rdma_context.cpp:904] Failed to register memory ... length 4294967296 ... on ionic_4 MC_RDMA_DATA_DIRECT=0: Cannot allocate memory [12]
  (with 1 GiB chunks: "... Invalid argument [22]" after ~7 chunks)
client_service.cpp] register_local_memory_failed ... error=-202
real_client.cpp] Failed to mount segment: INVALID_PARAMS  -> Failed to setup client
```

## What was tried (results in /shared_nfs/rbrugaro/infx_k31_atom/runs/*owner-probe*/*/probe.txt)
| node | memory state | config | result |
|---|---|---|---|
| 106 (12-07) | free 985 GB | 8 owners x 100 GiB, NICs 0-3 on NUMA 0, 4-7 on NUMA 1 | **all 8 mounted** (800 GiB) |
| 165 | free 444 GB, page cache 2.2 TB | 8 x 100 GiB, same split | NUMA 1 owners (ionic_4-7) fail |
| 165 | same | 8 x 40 GiB, same split | NUMA 1 owners fail; NUMA 0 owners OK |
| 165 | free ~1 TB | 8 x 40 GiB all on NUMA 0 (`OWNER_NUMA=0`) | **all 8 mounted** (used in the P/D runs) |
| 168 | NUMA0 free 549 GB, NUMA1 290 GB, cache 1.8 TB | 4 x 40 GiB NUMA 1 | all 4 fail |
| 168 | same | 4 x 40 GiB NUMA 0 | 3 of 4 fail |
| 168 | same | 4 x 40 GiB NUMA 1, MR size 1 GiB | all fail (EINVAL after ~7 GiB) |
| 168 | same | 4 x 20 GiB NUMA 0, MR 1 GiB | all 4 mounted; no THP fallback (thp_fault_fallback unchanged) |
| 235 | NUMA0 free 158 GB, NUMA1 7 GB, cache 2.4 TB | 4 x 40 GiB NUMA 0 / NUMA 1 | NUMA 0: 1 of 4; NUMA 1: 0 of 4 |
| 235 | **after evicting the model + image tars from page cache** (posix_fadvise DONTNEED): NUMA0 free 1.35 TB, NUMA1 532 GB | 4 x 80 GiB NUMA 0 | **all 4 mounted** |
| 235 | same | 4 x 80 GiB NUMA 1 | **all 4 fail** with 532 GB free on NUMA 1 |
| 235 | same | 8 x 120 GiB NUMA 0 memory on all 8 NICs | 1 of 8 mounted |

Also tried / ruled out:
- `echo 3 > drop_caches` and `compact_memory`: need --privileged (denied).
- posix_fadvise DONTNEED works for NFS-backed page cache (it also fixed a stale/corrupt page cache on 235).
- THP is fine (thp_fault_fallback does not move during the failing registrations).
- `/proc/zoneinfo`: only DMA32 + Normal zones per node (no Movable), so not a long-term-pin zone restriction.

## Reading
1. NUMA 1 host memory fails to register on the ionic VFs regardless of free memory and MR size (on 3 different nodes
   today), while the 12-07 run on node 106 registered 4 x 100 GiB on NUMA 1. Something per node / per boot (IOMMU
   mapping, VF DMA window, firmware) — not Mooncake config.
2. NUMA 0 registration needs the memory actually free (page cache crowds it out) and stops somewhere between 320 GiB
   and 960 GiB in total per node, which looks like a per-VM pinned/registered-memory or IOMMU-mapping budget.
3. Practical limit today: ~320 GiB of Store per node (NUMA 0, after evicting page cache). At C=64 AgentX that
   capacity churns (lookups hit, loads fail OBJECT_NOT_FOUND because entries are evicted between lookup and get).

## Questions for the endpoints side / cluster admins
- Did the endpoints LMCache / Mooncake setups hit "Failed to register memory ... Cannot allocate memory" on ionic VFs,
  especially for NUMA 1 memory, and what fixed it (kernel/IOMMU params, VF config, a pinned-memory limit, hugepages)?
- Is there a known per-VF or per-VM limit on registered host memory on these crusoe VMs?
