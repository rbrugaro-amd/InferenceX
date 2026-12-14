# Morning summary 2026-12-12 (Kimi-K3.1 ATOM vs vLLM, TP8/DCP8 1P2D C=64, 24 MI355X)

## Results (client numbers, AgentX C=64, 1 h, synthetic AL 3.363)
| run | what changed | out tok/s | per GPU | TTFT p50 / p90 / mean | ITL p50 | status |
|---|---|---|---|---|---|---|
| vLLM repro (Spur) | — | **2,701** | 112.5 | 1.68 / 5.43 / 2.63 s | 9.13 ms | reference |
| R11 | fused MoE chain, mono off, top-k split, DSA+drafter flags | 2,409 | 100.4 | 1.38 / 5.99 / 4.05 s | 10.1 ms | clean; lost the last 5 min to a prefill backlog |
| R12 | + boundary fusions + #2604 + age cap 30 + tier 88 | — | — | — | — | stopped: B=14/18 decode graphs 3x slow (#2604) |
| R12b | R12 minus #2604 | (min 5-34 = R11 +1%) | — | — | — | prefill hung at min 35 (NCCL all-gather) |
| D1 | R12b, tier 72, profile windows | — | — | — | — | prefill stalled at min 7 |
| **D1b** | D1 with age cap 120 (prefill = R11) | **2,483** (min 0-53: **2,531**) | 103.5 | 1.41 / 5.59 / 2.93 s | 10.0 ms | prefill stalled at min 55; traces captured |
Details: notes/RESULTS_R11_C64_2026-12-11.md, notes/RESULTS_R12_C64_2026-12-11.md, notes/RESULTS_D1_2026-12-12.md.

D1b before its stall is our best TP8/DCP8 C=64 point: ~+5% over R11, ~6% below vLLM, with profiler windows on.

## Findings overnight
1. **#2604 (high-priority compute stream) makes every decode graph size B = 2 mod 4 run ~3x slower** (88-111 ms vs
   18-37 ms), standalone and in P/D. Cause: >4 HW compute queues per rank (4 Normal + 3 High; two High queues are created
   at model build by native code) -> a bad side-queue/launch-queue pairing adds ~35 us to every main-stream kernel.
   **Fix: GPU_MAX_HW_QUEUES=2 with ATOM_HIGH_PRIORITY_COMPUTE_STREAM=1** (env only, tree r6-hipq): all B=2..24 normal,
   B = 3 mod 4 sizes -1.6 to -2.3 ms, GSM8K 0.9925. Not yet run in P/D (Mooncake under Q=2 unverified).
   notes/TP8_DCP8_R12_GRAPH_SLOWDOWN_2026-12-11.md.
2. **Prefill stalls in 3 of 3 runs since the boundary fusions went in** (R12b min 35, D1 min 7, D1b min 55). The age-cap
   theory is excluded (D1b had 120). Common: decode tree r5-kda (fused AR+AttnRes+RMSNorm) and prefill on node 240; R11
   (no fusions, same node) was clean. Being analysed (goal 1 of the analysis agent).
3. **First in-P/D prefill traces** (D1b, +10/+30/+50 min) plus decode traces (+15/+45, +20): being compared with vLLM
   and standalone -> notes/D1_GAP_ANALYSIS_2026-12-12.md (in progress).
4. Prefill config changes (age cap 30, tier 88 GiB) showed no measurable gain in the minutes R12b ran.
5. 2P PP8 + DP16/EP16 at C=384 (4 nodes): 3,558 tok/s (111/GPU), TTFT p90 296 s: one prefill becomes a cold-cache sink
   under dp_sticky routing (16% prefix hit, 300 waiting). notes/RESULTS_2P_FS_C384_2026-12-11.md.

## Next
1. Read notes/D1_GAP_ANALYSIS_2026-12-12.md (stall cause + ranked gap list).
2. Until the stall is understood, the safe C=64 config is R11 + the #2604 Q=2 fix (no boundary fusions), or test the
   fusions on a different prefill node to separate "fusions" from "node 240".
3. 4-node stack: router change (cache-aware/least-queue between prefills), state tier 16 -> 48 GiB, decode graphs 1..24.

## Nodes (all expire today, UTC)
190 at 04:10, 240 at 04:20, 168 at 04:34, 189 at 05:16, 170 at 10:28. All idle now except CPU-only trace processing by
the analysis agent (s0/s1/b1/x0, finishing heavy work on 190/240/168 by 04:00). Nothing pushed upstream.

## Update 03:xx: analysis done (notes/D1_GAP_ANALYSIS_2026-12-12.md, bd1bead)
- **Prefill stalls are not P/D-caused.** All 8 prefill ranks enqueue the same NCCL all-gather and the GPU never completes it
  (R12b, D1, D1b; D1's watchdog did fire at 01:18). P/D sends were healthy (wait_data 0.0); the r4-dsa -> r5-kda diff touches
  only the model forward. **Node 240 GPU 6 shows 1,696,529 corrected HBM (UMC) errors**; every other GPU checked shows 0.
  Leading suspect: node 240. Test: rerun with the prefill off 240 (+ NCCL flight recorder, py-spy on stall, ECC each minute);
  report GPU 6 to the cluster admins.
- **Gap to vLLM (first 53 min, D1b vs vLLM):** TTFT mean +0.59 s (all in the burst tail: p99 27 vs 12.6 s; ATOM's p50 is
  better), decode +0.89 s per request (ITL 9.63 vs 8.71 ms). Decode = 60% of the gap.
- **Prefill in P/D:** 56 us/token vs 37.5 standalone vs vLLM 45.8. Collective waits (+7.1) and the P/D prefill running
  --enforce-eager. A ~240-300 ms host floor per step (13.5-17.6K HIP calls) makes small steps (27% of steps) cost 11.5% of
  prefill time.
- **Ranked fixes:**
  1. Burst-aware prefill admission (vLLM-style share; ATOM #4335): ~-0.5 s TTFT mean.
  2. A/B without --enforce-eager on the P/D prefill: ~-6% per full step.
  3. Fewer launches / graphs for small prefill steps: up to -11.5% prefill busy.
  4. The #2604 Q=2 fix: -0.6 to -0.8 ms a step.
  5. FP4 indexer + sparse-MLA decode: -0.5 to -1.0 ms.
  6. KDA verify: -0.3 ms.
  7. Host idle between decode steps: -0.4 ms.
- The boundary fusions work in P/D (D1b within 0.1-0.7 ms of vLLM per step at B=12-14 when traced).
- trace-layer-compare skill: no output on these traces (no MLA layers found in the vLLM trace; openpyxl missing).
