# GTT host-tier capacity / NUMA placement probe (node 168, 2026-12-11)
Scripts notes/tp8dcp8/gttprobe/ (alloc.py, alloc_pol.py, probe.sh, probe2.sh); logs runs/20261211T1912Z_gttprobe-168/.
Pinned host allocations as LMCache does them (torch pin_memory with HSA_USERPTR_FOR_PAGED_MEM=0 HSA_SVM_FOR_PAGED_MEM=0,
i.e. GTT), 16 GiB chunks, page cache of the model/image files dropped first (posix_fadvise). GPUs 0-3 = NUMA 0, 4-7 = NUMA 1.
GTT limit (mem_info_gtt_total) 1,477 GB; NUMA 0 1,411 GB, NUMA 1 1,407 GB.

| test | allocated | NUMA0 free before -> held | NUMA1 free before -> held | time |
|---|---|---|---|---|
| A: one container, 8 x 144 GiB, default | 1,152 GiB, all OK | 1,296 -> 112 GB | 815 -> 802 GB | 60 s |
| B: GPUs 4-7 in a 2nd container with --cpuset-mems=1 | 1,152 GiB, all OK | 1,299 -> 701 GB | 834 -> 234 GB | 51 s |
| C: one container, GPUs 4-7 set_mempolicy(MPOL_BIND, node 1) | 576 GiB | 1,299 -> 709 GB | 834 -> 827 GB | 31 s |
| D: one container, GPUs 4-7 CPU affinity to node 1 only | 576 GiB | 1,299 -> 709 GB | 834 -> 826 GB | 30 s |

- [M] GTT pages always land on NUMA 0 unless the container's cgroup cpuset restricts memory to node 1. Per-process
  memory policy or CPU affinity inside the container does not move them (the driver allocates them in kernel context
  under the cgroup's cpuset, not the task's mempolicy) [I].
- [M] Option 1 (bigger tier on NUMA 0): 1,152 GiB fits but leaves ~112 GB free on NUMA 0 with page cache dropped. Realistic
  ceiling ~1.0-1.1 TiB total (e.g. 8 x (88 KV + 48 state) GiB) vs today's 8 x (72 + 48) = 960 GiB.
- [M] Option 2 (split across NUMA): works only per container. Our TP8 prefill is one container, so it needs either two
  containers (ranks 0-3 / 4-7, cpuset-mems 0 / 1) or the tier allocated by a helper in a node-1 cgroup and shared over IPC.
  Both are launcher/code work, not config.
