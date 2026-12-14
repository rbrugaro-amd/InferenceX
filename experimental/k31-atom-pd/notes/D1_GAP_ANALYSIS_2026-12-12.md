# D1 / D1b: why the ATOM prefill stalls, and what is left of the gap to vLLM (2026-12-12)

Kimi-K3.1-Pro FP4, ATOM 1P TP8/DCP8 + 2D TP8/DCP8 (24 MI355X) at AgentX C=64, against vLLM's identical layout
(`runs/20261211T0214Z_k31-vllm-c64-repro`). Desk analysis plus CPU-only jobs on the runners (s0 = node 240, s1 = 190,
b1 = 168, x0 = 189). Tags: [M] measured in logs or traces, [R] read in source, [I] inferred.

## TL;DR

**Goal 1: the stalls are not caused through P/D. The evidence points at node 240 (or a latent prefill race), not at the decode.**
- [M] All three stalls have the same shape. All 8 prefill TP ranks enqueue the same NCCL `_ALLGATHER_BASE` (a DCP
  gather) and then 30-37 more collectives. The GPUs never complete it, and every rank reports the same
  last-completed sequence number:
  - R12b: SeqNum 590885; enqueued up to 590915, completed up to 590884.
  - D1: SeqNum 283993; enqueued up to 284030, completed up to 283992. The note said "no watchdog", but the watchdog did
    fire at 01:18:29, after the 600 s timeout.
  - D1b: same log signature. Its servers were stopped at 02:50, before the 600 s timeout.

  So the host thread of each rank kept running and the hang is on the GPU side, inside the node's own TP group.
- [M] The P/D path was healthy up to the stall:
  - The last `PD-SEND-PROF` sends finished in 3.7-6.4 ms, with queue wait ≤ 0.3 ms and data wait 0.
  - The decodes logged no errors. They kept generating and drained to `Running: 0` 60-80 s after the prefill stopped.
  - The LMCache pins are a consequence of the stall, not a cause. They are the prefill's own CPU-tier objects, pinned
    at the moment of the stall (156 per rank in D1, 168 in D1b) and never released because the step never ended.
- [R] The decode tree that coincides with the stalls (r4-dsa → r5-kda, 3 commits) touches only the model forward and
  its tests: `akr_attnres.py`, `model.py`, `akr_moe.py`, `replayssm.py`, envs. It does not touch the KV connector, the
  scheduler or any group shared with the prefill. The decode's collectives run on other nodes, in other process groups.
- [M] **New: node 240 GPU 6 has 1,696,529 correctable HBM (UMC) ECC errors.** Every other GPU on 240, and all GPUs on
  190, 168 and 189, show 0. No bad pages are retired and the count did not move over 90 s idle.
  - R12 (45 min, the same r5-kda fusions plus #2604) ran on 240 without a stall.
  - The same prefill tree ran ~6 h on three other nodes without a stall (R5, R7, R8, R10, R11-1P1D).

  So the decode change is not a clean separator. Node 240 and a load-dependent prefill collective race are both open.
- Next test (§1.5): D1b unchanged but with the prefill on a node other than 240, plus NCCL flight recorder,
  per-minute ECC sampling and a py-spy dump on stall. If it hangs on another node, rerun on 240 with the R11 decode
  (r4-dsa) to settle "decode coupling vs prefill race".

**Goal 2: the per-request gap, D1b (first 53 min) vs vLLM (same 53 min of its hour)** [M, `profile_export.jsonl`]

| | D1b | vLLM | Δ |
|---|---:|---:|---:|
| TTFT mean / p50 / p90 / p99 | 2.93 / 1.39 / 5.54 / 27.0 s | 2.34 / 1.53 / 4.56 / 12.6 s | **+0.59 s** mean (p50 ATOM better) |
| share of the TTFT sum from requests ≥ 20 s | 26 % | 10 % | tail = +0.53 s of the +0.59 |
| decode per request | 1,003 tok × 9.65 ms = 9.67 s | 1,000 × 8.79 = 8.78 s | **+0.89 s** |
| steady ITL (tokens 3+) / time to 2nd token | 9.63 ms / 32 ms | 8.71 ms / 94 ms | +0.92 ms a token (+10.6 %) |
| acceptance (tokens a step) | 3.363 | 3.355 | same |

- Decode is 60 % of the per-request gap (+0.89 of +1.48 s) and the TTFT tail is the other 40 %. The decode GPU never
  waits for work:
  - `Running: 0` in 0.3 % / 0 % of Engine samples.
  - No step longer than 60 ms in any trace window.
  - The GPU idles only 2.2-3.2 % between steps (host-paced) and 4.2-5.1 % inside the verify graph.
- **Decode, per step**:
  - ATOM ≈ 32.4 ms at Running 12.9; vLLM ≈ 29.2 ms at 12.25 (ITL × acceptance).
  - Unprofiled at the same B (Engine lines): +1.1 to +3.7 ms.
  - In the traces at good graph sizes, D1b is now within 0.1-0.7 ms of vLLM (B=10 28.34 vs 28.22, B=12 31.05 vs 30.37;
    vLLM's profiler inflates it by ~1.3-2.3 ms, ATOM's by ~0.5-1).
  - The fused AR + AttnRes + RMSNorm works: −0.55 ms a step at B=12 and −1.9 at B=14 against R11.
  - What is left: the B ≡ 3 (mod 4) graphs (still +1.5 to +3.1 ms on 25 % of steps), DSA/MLA +0.74, KDA +0.66,
    between-step host idle +0.40, leftover AttnRes/norm/AR +0.54, DCP gathers +0.20.
- **Prefill, first in-P/D traces**:
  - Full 8K steps in P/D cost 56 µs/token, against 37.5 µs standalone (same r5 tree) and 45.8 µs for vLLM's 18K steps.
  - 43 % of the traced prefill wall time is in steps under 4K tokens. They run on a ~240-300 ms host floor
    (13.5-17.6K HIP runtime calls a step) whatever their size: 316 tokens at 254K context take 307 ms, of which 61 ms
    is compute and 269 ms waiting in all-reduces.
  - Over the hour (`STEP-PROF`, minutes 5-53), steps under 4K tokens are 27 % of steps and 21 % of prefill step time.
    Their cost above the full-step rate is 332 s, **11.5 % of prefill wall time**, and the prefill is 84 % busy
    (vLLM 76 %).
  - P/D send/offload work on the prefill GPUs is negligible: LMCache pack/unpack 0.02 µs/token, side-stream copies
    0.4 µs/token, and no Mooncake kernels.
- Ranked fixes are in §2.5. In short:
  1. TTFT tail scheduling, −0.5 s mean TTFT.
  2. Prefill host floor: drop `--enforce-eager` on the P/D prefill (A/B), then small-token prefill graphs; ~−10 % of
     prefill busy time.
  3. Decode B ≡ 3 (mod 4) serialization, −0.6 to −0.8 ms a step.
  4. FP4 indexer + FlyDSL sparse MLA, −0.5 to −1.0 ms.
  5. KDA verify core, −0.3.
  6. Between-step host idle, −0.4.

---

## 1. Goal 1: the prefill stalls

### 1.1 Timeline of each stall (prefill0/server.log, node 240) [M]

| | R12b (`20261211T2307Z…r12b-1h`) | D1 (`20261212T0036Z…d1diag-1h`) | D1b (`20261212T0121Z…d1bdiag-1h`) |
|---|---|---|---|
| last STEP-PROF | L434087 `00:08:11 … step=7427 reqs=5 toks=8146 … step_ms=421.5` | L126018 `01:08:29 … step=3593 reqs=5 toks=8168 … step_ms=453.5` | L681198 `02:41:01 … step=10002 reqs=6 toks=8144 … step_ms=373.0` |
| the step that never finished | L434093 `Scheduled prefill batch: 5 reqs, 8134 new tokens (done: [32768, 111616, 99328, 0, 56320] …) req_ids: (5784, 5791, 5788, 5785, 5790)` | L126019 `4 reqs, 8104 new tokens (done: [164864, 48256, 0, 0] …) (1692, 1637, 1693, 1694)` | L681210 `4 reqs, 8099 new tokens (done: [183296, 83072, 50176, 40960] …) (9081, 9080, 9107, 9105)` |
| host entered it on all ranks | 7 `upload_numpy` at 00:08:11, **the 8th at 00:08:16** (L434134): one rank was 5 s late on the host | 8 `upload_numpy` at 01:08:29-30 | 8 `upload_numpy` at 02:41:02, then no FWD-PROF for fwd 10003 |
| last P/D send | L434104 `PD-SEND-PROF req=2865 queued_ms=0.1 wait_data_ms=0.0 rdma_ms=6.3 total_ms=6.4` | L126024 `req=751 … total_ms=3.6` | L681185 `req=4721 queued_ms=0.1 wait_data_ms=0.0 rdma_ms=4.5 total_ms=5.1` |
| watchdog | L436024 `00:18:11 [Rank 0] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=590885, OpType=_ALLGATHER_BASE, NumelIn=9129600, NumelOut=73036800 …) ran for 600025 ms`; L436028 `last enqueued work: 590915, last completed work: 590884` (identical on all 8 ranks) | L128210 `01:18:29 … SeqNum=283993, OpType=_ALLGATHER_BASE, NumelIn=56457216 …`; L128211 `last enqueued work: 284030, last completed work: 283992` (all 8 ranks) | none: stopped 02:50, < 600 s after the stall |
| LMCache pins | none logged | L126726 `01:13:29 Pin timeout … Elapsed time: 300.74s` → pinned 01:08:29.1; `Force unpinned 156 timeout objects` × 8 ranks | L682239 `02:46:11 … Elapsed time: 309.57s` → pinned 02:41:01.9; 168 objects per rank (239 on one) |
| other | | L127982/L127993 `01:16:56 Failed to start profiling … no reply to utility command 'start_profile' from DP rank(s) [0] within 300.0s` | |

- The NCCL ops per step (`nccl:_all_gather_base` 74 + `all_to_all` 2 in the D1b trace) and the 30-37 ops enqueued after the
  hung one put the hang in the middle of a forward, not at a step boundary [M counts, I position]. The two element counts
  differ (9.1 M vs 56.5 M), so it is not one fixed shape.
- The pinned objects match the step's long request [M timing, I mapping]:
  - D1: 156 chunks × 1,024 ≈ 160K tokens, against request 1692 (165,702 tokens, prefix 164,864 done).
  - D1b: 168 chunks ≈ 172K, against request 9081 (189,259 tokens).

  These are prefill-side LMCache lookups for the step that never completed. Mooncake P/D does not pin LMCache objects.

### 1.2 What the decodes were doing [M]

- No `Traceback | ERROR | timeout | failed` in decode0 or decode1 in any of the three runs.
- D1b decode0:
  - At 02:41:01, `Running: 12 reqs, Waiting: 0`, 1,533 tok/s;
  - it drained to `Running: 0` at 02:42:21 (L32880);
  - then printed aiter's idle notice `No available shared memory broadcast block found in 60.0 seconds`.
- D1b decode1 drained by 02:41:39. Last ≥ 100 tok/s Engine line: R12b 00:09:27 / 00:09:15; D1 01:09:20 / 01:09:26.
- The decodes never stop first: they keep generating until their requests finish. They are downstream of the prefill.

### 1.3 Can a decode-side change stall the prefill through P/D? No mechanism found [R/M]

| path | finding |
|---|---|
| KV transfer protocol | [R] The r4-dsa..r5-kda diff (`git diff --stat d7ab7498a 175fe3ec8`) touches `atom/config.py`, `fla_ops/replayssm.py`, `models/kimi_k3/{akr_attnres,akr_moe,model}.py`, `utils/envs.py`, docs and tests. No `kv_transfer/`, scheduler or engine code. The prefill pushes (`PD-SEND-PROF … rdma_ms`), so the decode never reads or writes prefill GPU memory. |
| decode not confirming → producer blocks | [M] Every send completed in ms with `wait_data_ms=0.0` right up to the stall. Even a blocked send thread would hold blocks on the host. It cannot leave a GPU collective unfinished with every rank 30+ ops past it. |
| shared collective / mailbox | [R] The decode's TP/DCP groups are on 190/168, created by other processes. The prefill's `_ALLGATHER_BASE` is PG 2 of the prefill's own 8 ranks (`[PG ID 2 PG GUID 3]`). The fused AR kernel (amd_kernels) uses IPC buffers of the decode node only. |
| LMCache pins | [M] Prefill-side CPU-tier objects, pinned at the stall moment (§1.1). A consequence. |
| load / timing | [M] Prefill load is the same as R11. Prompt throughput is 14.1K (D1b) vs 13.9K tok/s (R11) and Waiting 3.0 vs 2.5 over minutes 5-53, so the decode change does not push the prefill into a new regime. |

### 1.4 Node 240 vs a prefill race [M/I]

- ECC (`amd-smi metric --ecc`, `--ecc-blocks`, `bad-pages`; `runner/logs/s0-health*-s0.log`):

  | node | GPU 6 | other GPUs |
  |---|---|---|
  | 240 | **1,696,529** UMC correctable, 0 uncorrectable, 0 deferred, no retired or pending pages | 0 |
  | 190, 168, 189 | 0 | 0 |

  - The count stayed at 1,696,529 from 02:56:11 to 02:57:42 (idle).
  - XGMI_WAFL 0. PCIe replay / NAK / recovery 0 on all GPUs.
  - `dmesg` / `journalctl` / `kern.log` are not readable (not in `adm`). `kern.log` on 240 is 310 MB.
- Run history of the same prefill tree (`src/atom-k31-tp8-prefill-r5`; `STEP-PROF` first/last, `Watchdog` count):

  | prefill node | runs | stalls |
  |---|---|---|
  | .151.168 | R5, R7, R8 (3 × 79 min) | 0 |
  | .159.222 | R10, R11-1P1D (71 + 70 min) | 0 |
  | .149.211 | R9 (27 min) | 0 |
  | **240 (.151.128)** | R11 (79 min, decode r4-dsa) 0; R12 (45 min, decode r6-hipq = r5-kda fusions + #2604) 0; R12b (53 min) 1; D1 (26 min) 1; D1b (73 min) 1 | **3 in 152 min**, all after 23:05 on 12-11 |

- Reading:
  - The decode fusions ran 45 min on 240 without a stall (R12). R12 and R12b have identical prefill configs and differ
    only by #2604 on the decode.
  - At ~1 stall per 50 min, the chance of R12's 45 clean minutes is ~0.4. So R12 does not exonerate the fusions
    statistically [I]. But no mechanism connects them (§1.3).
  - On node 240 the facts are a GPU with 1.7 M corrected HBM errors (unknown when they accrued) and every stall on that
    node.
  - One R12b host thread ran 5 s late into the hung step. That fits a driver-level stall, for example pinned-host
    allocation (`upload_numpy … staged through a fresh pinned block every call`) or RAS handling, but it is not proven
    [I].
- The remaining software candidate is a load-dependent hang in the prefill's own GPU collectives. One rank's stream
  would be stuck in or before a custom peer kernel (quick RS/AG, `allgatherv`, `cross_device_reduce`, DCP context push),
  and the NCCL gather queued behind it never starts on that rank. The other 7 then spin in it. That matches "all ranks
  enqueued, none completed" [I]. It was never seen in ~6 h on other nodes.

### 1.5 Test to run next (distinguishes the two)

1. **D1b unchanged, prefill on a node other than 240** (decodes as before), 60-75 min. Add:
   - `TORCH_NCCL_TRACE_BUFFER_SIZE=2000 TORCH_NCCL_DUMP_ON_TIMEOUT=1`: the flight recorder names the hung op and
     shows each rank's state.
   - A driver watchdog: if no `STEP-PROF` for 60 s, run `py-spy dump --native` on all 8 ranks, `amd-smi metric --ecc`
     and `rocm-smi --showpids`.
   - `amd-smi metric --ecc` on the prefill node every 60 s in the background, to correlate counter jumps with stalls.

   No stall → node 240. A stall → software; go to step 2.
2. **The same run on 240 with the R11 decode tree (r4-dsa, no AKR flags).**
   - A stall → prefill or node, not the decode.
   - No stall while step 1 stalled → the decode change matters through load or timing. Then bisect
     `ATOM_K3_AKR_ATTNRES_AR` / `_INPUT`.
3. Meanwhile, have node 240 GPU 6 checked (`amd-smi` RAS history, HBM test). Don't schedule prefill there until then.

---

## 2. Goal 2: the remaining gap to vLLM

### 2.1 Inputs [M]

| what | where |
|---|---|
| D1b prefill0 rank 0, +10/+30/+50 min (P10/P30/P50; 9.8 / 8.3 / 10.0 s, 61 steps) | `runs/20261212T0121Z…d1bdiag-1h/prefill0/torch_prof/rank_0/*015725*, *021728*, *023734*` → `analysis/p_t{1,2,3}.pkl` |
| ATOM standalone prefill r4 (as asked; `--level 3`, prefill-r4 tree) | `runs/20261210T1626Z…reprofile-prefill-r4/solo0/torch_prof/rank_0/` → `analysis/solo_t{1,2,3}.pkl` |
| ATOM standalone prefill **r5-all** (same tree as D1b, `--level 3`), the like-for-like reference | `runs/20261210T1826Z_k31-tp8-prefill-r5-all/solo0/torch_prof/rank_0/` → `analysis/solo5_t{1,2}.pkl` |
| vLLM prefill rank 0 (9 steps, 8.6 s) | `runs/20261211T0214Z…vllm-c64-repro/analysis/vp_rank0.pkl` (existing) |
| D1b decode0 +15 / +45, decode1 +20 (20 s each; 679 / 790 / 637 steps) | `analysis/d0_t1, d0_t2, d1_t1` (`.pkl`, `_ss.json` step_split, `_pd.json` pd_steps) |
| vLLM decode0 rank 0, R11 decode0 | `…vllm-c64-repro/analysis/vd_rank0_ss.json`, `…r11-1h/analysis/r11_rank0_ss.json` |
| per-request client data | `results/conc_64/aiperf_artifacts/profile_export.jsonl` (D1b, R11, vLLM) |

All analysis outputs are in `runs/20261212T0121Z_k31-tp8dcp8-c64-d1bdiag-1h/analysis/`. The new tools are in
`notes/tp8dcp8/d1gap/` (stdlib, streaming pickles; the heavy steps ran on x0/s0/s1/b1):

| tool | what |
|---|---|
| `prefill_cmp.py` | one row per prefill step for ATOM and vLLM with one category map |
| `prefill_summary.py` | tables |
| `host_bound.py` | host vs GPU per step |
| `step_waits.py` | where the collective time sits in a step |
| `engine_stats.py`, `step_by_b.py` | Engine-line batch, idle, and unprofiled step time by B |
| `ttft_cmp.py`, `itl_split.py` | per-request TTFT / ITL splits |
| `up/` | upstream searches |

Skills:
- `trace-layer-compare` ran on x0 (`runner/logs/x0-d1g-tlc.log`). It segments the D1b decode1 trace (93 layers: 69 KDA /
  24 MLA; KDA layer #36 262.9 µs, MLA layer #39 420.6 µs at B=16). It fails on the vLLM trace ("could not find both KDA
  and MLA layers", KDA=67, MLA=0), and openpyxl is missing on the host, so it produced no workbook.
- `rocm10-graph-relabel` was not needed: the traces were checked earlier (`VLLM_VS_ATOM_R11_DECODE_GAP` §2).
- The layer-level comparison comes from `step_split.py` / `cmp_split.py`, as before.

### 2.2 Per request: where the +1.48 s goes [M]

`ttft_cmp.py`, `itl_split.py`, measured phase, first 53 min of each hour (D1b stalled at 55):

| | D1b | R11 (same 53 min) | vLLM (same 53 min) |
|---|---:|---:|---:|
| requests | 8,026 | 8,034 | 8,501 |
| TTFT mean / p50 / p90 / p99 (s) | 2.93 / 1.39 / 5.54 / 27.0 | 2.63 / 1.33 / 4.70 / 25.1 | 2.34 / 1.53 / 4.56 / 12.6 |
| mean TTFT without requests ≥ 20 s | 2.21 | 2.08 | 2.13 |
| TTFT turn 0 (cold) / later turns | 4.32 / 2.70 | 3.80 / 2.45 | 2.90 / 2.25 |
| ITL (token-weighted) / steady (tokens 3+) | 9.65 / 9.63 ms | 9.99 / 9.96 | 8.79 / 8.71 |
| time to 2nd token (KV handoff already in TTFT) | 32 ms | 33 | 94 |
| out tokens | 1,003 | 997 | 1,000 |

- TTFT by 5-min bin, D1b vs R11 (requests / ≥ 20 s / mean):

  | bin | D1b | R11 |
  |---|---|---|
  | 5 | 923/62/5.7 | 947/33/5.0 |
  | 20 | 730/18/3.8 | 723/22/3.6 |
  | 50 | 918/23/3.8 | 1,011/52/5.7 |
  | other bins | 1.2-3.1 | about the same |

  vLLM's worst bins are 15 (4.6) and 55 (4.6). The gap is concentrated in the burst bins: a prefill tail, not a
  per-request floor. The p50 is better on ATOM.
- The r5-kda decode cut ITL 9.96 → 9.63 ms (−3.3 %) against R11 [M]. TTFT is unchanged in kind: same bins, same tail.
- The profile windows did not visibly hurt TTFT. The bins that contain them (10, 30, 50) are no worse than R11's
  [M].

### 2.3 Prefill [M]

`prefill_cmp.json`, `prefill_summary.md`, `host_bound.log`.

Per window (GPU idle = no kernel or copy on any stream):

| window | steps | wall s | tokens / step | µs / token | GPU idle | wall in steps < 4K tokens | mean period, steps < 1.5K tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| P10 (+10 min) | 23 | 9.80 | 4,854 | 87.8 | 17.5 % | 48 % | 542 ms |
| P30 (+30) | 15 | 8.34 | 3,336 | 166.6 | 36.3 % | 65 % | 701 ms |
| P50 (+50) | 23 | 9.99 | 6,201 | 70.1 | 7.7 % | 18 % | 363 ms |
| ATOM P/D, all | 61 | 28.13 | 4,988 | 92.4 | 19.6 % | 43 % | 599 ms |
| standalone r5 (8K × 1, 8-139K ctx) | 33 | 10.53 | 8,192 | 38.9 | 0.4 % | 0 | – |
| standalone r4 | 38 | 16.36 | 8,192 | 52.5 | 16.2 % (one 401K-ctx warm step) | 0 | – |
| vLLM P/D | 9 | 8.64 | 16,429 | 58.4 | 1.3 % | 0 | – |

Per category, µs per prompt token (wall-attributed: busy time split evenly over concurrent kernels):

| µs / token | ATOM P/D full (≥ 7K tok, n=25) | standalone r5 8K (n=32) | vLLM full (≥ 17K tok, n=7) | ATOM P/D small (< 4K tok, n=25) |
|---|---:|---:|---:|---:|
| Comm: row-tail RS/AG (`quick_rs_ag`, `allgatherv`) + TP all-reduce | **15.79** | 8.67 | 6.37 (SP pull-AG / push-RS) | **78.50** |
| Comm: DCP gathers / context push / ShardQ / a2a | 3.76 | 0.91 | 3.44 | 8.72 |
| Comm: symmetric-memory barriers | 0 | 0 | 2.17 | 0 |
| MoE experts (ATOM TP8 MXFP4; vLLM MegaMoE EP8) | 6.72 | 6.42 | 12.38 | 15.14 |
| MoE router / latent tail / act | 1.76 | 1.74 | 0.28 | 2.48 |
| Dense GEMM fp8 + bf16 | 9.30 | 8.27 | 10.56 | 21.71 |
| MLA attention (sparse attn, LSE combine, KV write) | 3.46 | 3.47 | 1.56 | 3.76 |
| DSA indexer | 2.11 | 1.47 | 4.41 | 3.16 |
| KDA | 3.11 | 2.78 | 1.53 | 3.32 |
| Norm / quant / elementwise | 4.32 | 2.03 | 1.28 | 4.77 |
| AttnRes | 1.20 | 1.16 | 0.69 | 5.53 |
| Memcpy (DtoD / DtoH / HtoD) | 1.89 | 0.45 | 0.01 | 1.71 |
| P/D-offload kernels (LMCache pack/unpack) | 0.02 | 0 | 0 | 0.05 |
| **= busy / idle / period** | 53.5 / 2.8 / **56.2** | 37.4 / 0.2 / **37.5** | 45.0 / 0.8 / **45.8** | 148.9 / 87.0 / **235.9** |
| mean tokens a step / mean period | 7,880 / 443 ms | 8,192 / 307 ms | 17,874 / 818 ms | 2,043 / 482 ms |
| mean context a request | 102K | 73K | n/a | 121K |

Findings:

1. **Prefill steps have a host floor of ~240-300 ms, and small steps sit on it.**
   - [M] `host_bound.py`: `ATOM::run_model` takes 232-383 ms on the CPU in P/D and 244-295 ms standalone, issuing
     12.5-17.6K HIP runtime calls a step (≈ 17 µs each).
   - A full 8K step's GPU work (~200-220 ms of compute + 85-90 ms of collectives standalone) just covers it.
   - A small step does not. Examples:

     | step | host | GPU span | compute | collective wait |
     |---|---:|---:|---:|---:|
     | 316 tokens at 254K ctx (P30 #10) | 237 ms | 307 ms | 61 ms | 269 ms |
     | 724 tokens (P10 #21) | 245 ms | 253 ms | 83 ms | 207 ms |

   - `step_waits.py`: in these steps the ~370 all-reduces take ~0.6 ms each, evenly over the forward (21-28 ms per tenth
     of it). Rank 0 waits for the slowest rank's host at every layer. It is not one stuck rank.
   - Over the hour (`STEP-PROF`, min 5-53, 6,517 steps):
     - steps < 4K tokens: 27 % of steps, 21 % of step time, mean 290 ms for 2,001 tokens;
     - steps < 1.5K tokens: 278 ms (n=673);
     - full steps: 405 ms, 50.1 µs/token.
   - Excess of the small steps over the full-step rate: **332 s of 2,880 (11.5 %)**. R11: 351 s.
   - Why small steps: AgentX turns carry 30-800K of cached prefix and only 0.2-4K new tokens (`Scheduled prefill
     batch … done: [150784], new: [222]`). When the queue is short, the 8,192 budget fills with 1-2 requests.
2. **Full P/D steps cost +18.7 µs/token over standalone on the same tree.**
   - Collective wait +7.1: the same host pacing, with per-rank host jitter from the connector threads [I].
   - DCP gathers at longer contexts and multi-request steps +2.85.
   - Eager mode: P/D prefill runs `--enforce-eager` (command.txt), standalone `--level 3`. Norm/elementwise +2.3, and
     the eager host takes 276-340 ms on an 8K step against 245 ms.
   - DtoD copies +1.1; idle +2.6.
3. **Against vLLM's full steps (45.8 µs/token), ATOM P/D full steps are +10.5.**
   - ATOM is ahead on MoE (−5.7: TP8 MXFP4 vs MegaMoE EP8) and dense GEMMs (−1.3).
   - It is behind on comm (+7.6 including vLLM's barriers), norm/AttnRes/elementwise (+3.6), MLA (+1.9), KDA (+1.6)
     and idle (+2.0).
   - ATOM standalone (37.5) is below vLLM. The ATOM kernels are competitive; the P/D-specific losses are host pacing
     and comm wait.
   - vLLM also runs 2.2× more tokens a step (18,432 budget against 8,192), so its per-step floor is spread over more
     tokens.
4. **The P/D send and offload cost little on the prefill GPU** (P10 window, all streams):
   - LMCache `_pack/_unpack_chunk_major` 8.3 ms per 10.3 s;
   - side-stream DtoH 75 ms and HtoD 31 ms, overlapped;
   - no Mooncake kernels: RDMA is done by the NIC.

   The `OFFLOAD-SAVE-PROF` host path is 6-7 ms a request on its own threads.
5. Prefill capacity:
   - Prompt throughput over minutes 5-53 is the same: 14,111 (D1b) vs 13,821 tok/s (vLLM). But ATOM is busy 84 % of
     the time (`STEP-PROF` gaps 450 s of 2,880) and vLLM 76 % (`Running: 0` in 24 % of samples).
   - Near saturation, queueing grows like ρ/(1−ρ): 5.3 at 0.84, 3.2 at 0.76. That is why ATOM's bursts (min 5-10,
     15-25, 50-55) turn into a ≥ 20 s tail [I].
   - Scheduling adds to it: shortest-first with a 120 s age cap lets long-context turns wait. Cold turns: 4.32 vs
     2.90 s; p99 27 vs 12.6 s.

### 2.4 Decode [M]

`cmp_split.py` on step_split rows (V = vLLM, A = R11, D = D1b decode1, D10a = D1b decode0). Normal steps only: rank wait
< 0.3 ms, no host stall. Wall-attributed ms a step:

| ms a step | V10 | D10 | D10a | V12 | A12 | **D12** | V14 | A14 | **D14** | V11 | A11 | **D11** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MoE block | 14.60 | 14.20 | 14.82 | 16.34 | 15.37 | 15.91 | 17.64 | 16.40 | 16.14 | 14.62 | 16.23 | 16.45 |
| DSA/MLA attention | 3.29 | 3.31 | 3.56 | 3.19 | 4.09 | 3.93 | 3.49 | 4.23 | 3.54 | 3.30 | 4.59 | 4.47 |
| KDA | 1.31 | 1.96 | 1.96 | 1.32 | 1.96 | 1.98 | 1.35 | 1.98 | 1.99 | 1.32 | 1.95 | 1.97 |
| Norm / AttnRes / quant | 0.30 | 0.68 | 0.69 | 0.30 | 2.09 | 0.68 | 0.35 | 2.13 | 0.69 | 0.30 | 2.05 | 0.65 |
| Dense GEMM | 3.07 | 2.36 | 2.37 | 3.17 | 2.53 | 2.50 | 3.34 | 3.25 | 3.21 | 3.11 | 2.55 | 2.53 |
| Comm: TP all-reduce (left after fusion) | 0.06 | 0.34 | 0.30 | 0.06 | 1.99 | 0.22 | 0.07 | 2.14 | 0.34 | 0.06 | 1.85 | 0.32 |
| Comm: fused AR + AttnRes + RMSNorm (same amd_kernels kernel on both) | 2.34 | 2.23 | 2.23 | 2.49 | – | 2.38 | 2.65 | – | 2.53 | 2.40 | – | 2.30 |
| Comm: DCP gathers | 0.21 | 0.38 | 0.39 | 0.23 | 0.42 | 0.43 | 0.22 | 0.49 | 0.48 | 0.21 | 0.38 | 0.39 |
| Drafter | 0.74 | 0.85 | 0.85 | 0.76 | 0.88 | 0.87 | 0.80 | 0.91 | 0.91 | 0.75 | 0.86 | 0.86 |
| Sampling / prep (+ vLLM LM head) | 0.80 | 0.50 | 0.49 | 0.89 | 0.50 | 0.51 | 0.96 | 0.52 | 0.52 | 0.83 | 0.49 | 0.50 |
| idle inside verify | 1.47 | 1.17 | 1.17 | 1.49 | 1.17 | 1.16 | 1.54 | 1.17 | 1.18 | 1.45 | 1.69 | 1.69 |
| idle between steps | 0.09 | 0.53 | 0.51 | 0.09 | 0.53 | 0.49 | 0.09 | 0.54 | 0.50 | 0.09 | 0.55 | 0.55 |
| **compute step (busy − rank wait + idle)** | **28.22** | **28.34** | 29.23 | **30.37** | 31.60 | **31.05** | **32.48** | 33.79 | **31.86** | **28.78** | 33.21 | **32.55** |
| per KDA / DSA layer (µs) | 244 / 411 | 245 / 397 | 252 / 416 | 266 / 431 | 269 / 464 | 266 / 449 | 284 / 462 | 290 / 491 | 279 / 445 | 245 / 413 | 280 / 500 | 275 / 488 |
| steps | 8 | 32 | 39 | 4 | 66 | 109 | 4 | 172 | 35 | 4 | 45 | 101 |

- **The fusions landed** (D vs A):
  - At B=12 the boundary ops (AR + AttnRes + norm) go 4.08 → 3.28 ms, and the compute step −0.55 ms.
  - At B=14, −1.9 ms.
  - The per-KDA-layer attention half is back at vLLM's level.
- **B ≡ 3 (mod 4) graphs are still serialized** (all D1b sizes, median period, `d*_ss.log`):

  | slow size | step | neighbour | step | Δ |
  |---|---:|---|---:|---:|
  | B=7 | 28.02 | B=8 | 26.48 | +1.5 |
  | B=11 | 32.55 | B=12 | 31.05 | +1.5 (+3.3 over B=10) |
  | B=15 | 35.26 | B=14 | 32.14 | +3.1 |

  ~25 % of the hour's steps fall on these sizes, so ≈ +0.6-0.8 ms averaged. #2604 fixed this but slowed B ≡ 2 (mod 4)
  3× in P/D (R12).
- **Idle and host gaps across the windows:**

  | window | between steps | inside verify | rank wait |
  |---|---:|---:|---:|
  | d0 +15 | 2.4 % | 4.5 % | 1.3 % |
  | d0 +45 | 3.2 % | 5.1 % | 0.3 % |
  | d1 +20 | 2.2 % | 4.2 % | 0.9 % |
  | R11 | 2.1 % | 3.7 % | – |
  | vLLM | 2.8 % | 2.6 % | 43 % (profiler) |

  - Host gap, end of postprocess → next forward: median 0.85-0.88 ms.
  - `prepare_model` waits 13.6-20.8 ms a step on the GPU, so the host is ahead.
  - No step longer than 60 ms; `Running: 0` in 0.3 % / 0 % of Engine samples.
  - **The decode never waits for work.** Its only idle is the ~0.5 ms host-paced gap a step and in-graph idle.
  - Batch over the windows: 6-16, mean 9.2 / 6.2 / 11.6. Engine Running matches the traced batch at the same instants:
    KV-pending requests are not hidden in Running.
- **Unprofiled step time by Running** (`step_by_b.py`: steady 10 s samples, step = Running × AL / gen):

  | B | 10 | 12 | 14 | 16 |
  |---|---:|---:|---:|---:|
  | D1b | 27.8 | 30.2 | 34.0 | 35.9 |
  | vLLM | 25.9 | 29.1 | 30.3 | 32.7 |
  | Δ | +1.9 | +1.1 | +3.7 | +3.2 |

  The samples are few (3-69 a cell), so read this as ≈ +2 ms at matched B. Versus the traces, vLLM's profiler adds
  ~1.3-2.3 ms (traced 28.2 / 30.4 at B=10 / 12) and ATOM's ~0.5-1, so the traces understate the real gap by ~1 ms [I].
- Per-step reconciliation [I]: ATOM 32.4 vs vLLM 29.2 ms (+3.2):
  - B ≡ 3 (mod 4) serialization: +0.7;
  - higher mean batch (12.9 vs 12.25, a consequence of slower steps): +0.4;
  - good-graph gap at matched B: +1.1-1.9, made of DSA/MLA +0.74, KDA +0.66, between-step idle +0.40, leftover
    AttnRes/norm/AR +0.54, DCP gathers +0.20, drafter +0.11, minus ATOM's MoE −0.43, GEMM −0.67, sampling −0.39, in-graph
    idle −0.33;
  - ~0.3-0.8 unexplained.

### 2.5 Ranked fixes

Effect is on per-request time unless stated. Upstream was searched 2026-12-12 (`notes/tp8dcp8/d1gap/up/search_out.txt`,
`pr_ATOM_{4297,3827,2381}.json`; unauthenticated, paced 7 s).

| # | fix | effect | evidence | upstream | effort |
|---|---|---|---|---|---|
| 1 | **Prefill burst tail: scheduling.** Partial-prefill reserve / admission share for long or aged requests, like vLLM's `PREFILL_ADMISSION_SHARE 0.5`. Re-test age cap 30 s once the stall is solved | **−0.5 s mean TTFT** (tail ≥ 20 s: 26 % → ~10 % of the TTFT sum; p99 27 → ~13 s) [M gap, I fix] | §2.2, §2.3 item 5 | ATOM **#4335 open** (shortest-first + partial-prefill reserve; we run its env); #4404 open (lift long-prefill clamp when alone); #3644 open (DP short-first) | **S** (config) |
| 2 | **Prefill host floor, step 1: drop `--enforce-eager` on the P/D prefill** (`--level 3`, as standalone) | eager host 276-340 → ~245 ms on 8K steps; norm/elementwise −2.3 µs/token (~−6 % of a full step); small steps follow the host [M standalone vs P/D] | §2.3 items 1-2 | none needed (flag) | **S**: A/B + GSM8K; check the P/D connector with compile |
| 3 | **Prefill host floor, step 2: fewer launches or graphs for small-token steps** (13.5-17.6K HIP calls a step) | up to the 11.5 % small-step excess (332 s/h), i.e. ρ 0.84 → ~0.75 → queueing −40 % [I] | §2.3 item 1 | ATOM **#4297 open** (Kimi-K3 prefill token graphs, PP TP1 only); #2381 open (TP host-control overhead, NUMA per-GPU binding); #3827 open (adaptive prefill step, PP only) | **L** (M for NUMA binding) |
| 4 | **Decode B ≡ 3 (mod 4) graph serialization** without #2604's B ≡ 2 (mod 4) regression | **−0.6 to −0.8 ms a step** (−2.0 to −3.3 on those sizes) ≈ −0.2 ms ITL | §2.4 | ATOM **#2604 open** (regresses P/D B=14/18 3×, R12); #3748 merged (side streams off: loses overlap); rocm-systems #17585 open | **M**: try `GPU_MAX_HW_QUEUES`, capture order, or #2604 with per-size checks |
| 5 | **DSA/MLA decode:** FP4 indexer + row-group logits; FlyDSL DCP8 sparse MLA | −0.5 to −1.0 ms a step | §2.4; earlier note §4.2 | ATOM #3042 merged (FP4 index, P/D cannot carry e8m0 yet); aiter #8177 merged, #7017 / #7537 open; no sparse-MLA decode PR (aiter #8220 open is GLM 64-head) | **L** (FP4 P/D format), **M** (MLA kernel) |
| 6 | **Prefill comm wait in P/D** (+7.1 µs/token over standalone): host jitter between ranks | ~−50 ms per 8K step (~−13 %) [I] | §2.3 item 2 | ATOM #2381 open (`ATOM_NUMA_BIND_PER_GPU`); #2737 open (prefetch MLA prefix all-gathers on a high-priority stream: DCP part) | **M** |
| 7 | **KDA verify core** | −0.3 ms net a step | §2.4 | ATOM #4365 open (two waves), #3330 open (HIP ReplaySSM), #3922 open (conv1d) | **M** |
| 8 | **Between-step host idle** (0.49-0.66 vs 0.09 ms) | −0.4 ms a step | §2.4 | ATOM #2381 open; #4403 open (draft prep in fewer launches) | **M** |
| 9 | Prefill budget 16K (vLLM 18,432) | spreads the floor in bursts; earlier `solo-mbt16k` profile exists | §2.3 item 3 | #3827 (PP-only adaptive budget) | **S** A/B |

Expected [I]:
- Items 4 + 5 + 7 + 8 take ~1.8-2.5 ms off the decode step, i.e. ITL 9.6 → ~9.0 ms, against vLLM's 8.7.
- Items 1-3 take the TTFT mean to ~2.3 s.
- Together: ~1.2 s off the 12.6 s cycle (TTFT + decode), back to vLLM's ~11.1 s and ~2,700 tok/s at C=64.

## 3. Unverified

- Whether GPU 6's correctable errors accrued during the stalled runs, and whether they relate to the hang. There is no
  earlier ECC snapshot of 240. The run with the prefill off 240 (§1.5) decides.
- Which DCP gather hangs. There is no flight recorder, and the two element counts (9.1 M, 56.5 M) did not map cleanly
  onto a shape.
- Prefill traces are rank 0 only. Which rank is late in host-paced steps is inferred from rank 0's collective waits
  (the earlier pdfinish note saw ranks 4 and 6).
- vLLM's prefill trace has 9 steps and no context lengths, and no step under 10K tokens, so vLLM's own small-step floor
  is not measured.
- The unprofiled step-by-B table has few samples a cell.
