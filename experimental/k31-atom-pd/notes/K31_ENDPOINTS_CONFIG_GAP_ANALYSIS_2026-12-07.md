# Kimi-K3.1-Pro + Inferact DSpark on the endpoints best config: gap analysis (2026-12-07)

**Target (the endpoints Kimi-K3 best, unchanged):** 2 x prefill PP8xTP1 (16 GPUs, LMCache CPU tier, PP mailbox, kv_balanced)
+ 1 x decode DP16-attention / EP16 MoE over 2 nodes (16 GPUs, MegaMoEInternode, opus MLA, tuned TP1 GEMMs, #4107 placement),
Mooncake P/D, atomesh `dp_sticky`, Inferact DSpark drafter (K3.1: `Inferact/Kimi-K3.1-Pro-DSpark`, 4 draft tokens).

**Starting point:** the endpoints images and kit as described in the handoff, not a new stack:
prefill `k3pd-atom-pp8-radix:main-pp` (ATOM tree = `c543d1bdf` + `n7/images/main-pp/patches/atom/0001-0023`; rebuilt here in
`scratch/ep-main-pp`, tree `bdfa3cd7` = STACK.md), decode `k3pd-atom-radixark:main-ar` + overlay `k3pd/dp16ep16` (`e651d8c8c`).

**Hypothesis (user):** this config beats TP8/DCP8 for K3.1 as it did for K3; better to close its gaps than to optimize TP8/DCP8 first.
The model supports it: K3.1 has the same hidden size, MoE (experts/top-k) and KDA layers as K3; it adds a DSA indexer on its 24 MLA
layers. The drafter is the part that changed most (K3's Inferact drafter was dense MLA; K3.1's is a sliding-window GQA).

Tags: [M] measured on GPUs, [R] read in code, [I] inferred.

## 1. What already works on the endpoints images with K3.1 [M]

- Prefill image, PP8xTP1: loads K3.1 (fused BF16 indexer projection with the quant exclusions), compiles, 63.6 GB KV per GPU;
  stops only at P/D registration (G1) (`runs/20261204T1644Z_nospec1`).
- Decode image + DP16 overlay: loads K3.1 and prepares MegaMoEInternode weights (same run); its failure there was the
  two-node NCCL store timeout from unequal weight loading, not a model issue. Being re-validated standalone (section 4).

## 2. Gaps, by component

| # | Component | Gap | Evidence | Size | Fix |
|---|---|---|---|---|---|
| G1 | Prefill P/D, PP | `kimi_mla_gdn_attn._with_kda_disagg_regions` refuses PP>1 with a sparse MLA indexer | [M] startup error; [R] `ep-main-pp` line 202 | **small-medium** | The generic MLA builder already numbers the DSA index regions per PP stage for a PP=1 peer (`aiter_mla.get_kv_transfer_tensors`: hybrid MLA rows from `full_attention_layers`, index rows after all KV rows via `global_compact_index_slot_by_layer`). Only the Kimi override refuses and its `_pp_consumer_region_indices` places MLA rows only (its count check fails once index regions are there). Fix: keep the base builder's MLA+index consumer indices, keep Kimi's KDA slot placement, drop the refusal. Check: base uses `get_pp_indices` -> must agree with the kv_balanced partition patch (0004). Test: CPU unit test + PP8 -> DP16 transfer + GSM8K. |
| G2 | Prefill -> DP16 decode, index cache | Producer TP1 (per stage), consumer DP-attention (TP8 x DP2): the index cache must map like the MLA rows did for K3 (no DCP on either side) | [I] | small | Expected to follow G1 (no DCP staging involved); verify in the same test. |
| G3 | Drafter load | K3.1 drafter (speculators format, `DSparkDraftModel`/SWA GQA) not loadable on either image | [R][M] | **solved upstream-draft** | ROCm/ATOM#4102. Ports onto both endpoints trees with `git apply --3way`: 12 of 13 files clean, 6 conflict hunks in `kimi_k3_dspark_gqa.py` (endpoints patches 0201-0203 touched it) [M]. |
| G4 | Drafter x P/D | #4102 refuses P/D | [R] | **solved (ours)** | Branch `infx/k31-dspark-ring-pd`: ring planes as Mooncake slot regions + TP split; ring KV as `per_request_state` for the LMCache codec [M on TP8/DCP8]. Port with G3. |
| G5 | Drafter x PP prefill | #4102 refuses PP: the ring lives in the KDA state slot; under PP each stage has its own slots; the ring is allocated by every stage's builder | [R] | **medium** | Ring only on the stage that runs the draft (last); taps are target layers 76,80,84,88,92 (1-based) -> with the K3 kv_balanced split they sit on the last 2-3 stages: reuse the endpoints PP aux relay (0106 `pd-pp-drafter-custom-aux-capture`, built for the GQA drafter) for the taps; P/D: place the last stage's ring regions after the consumer's KDA groups (extends `_pp_consumer_region_indices`); the ring's PAGE checkpoint plane under the per-stage checkpoint store (0004). |
| G6 | Drafter x DP16 decode | #4102 sizes ring heads by `tensor_parallel_size` and its drafter uses `QKVParallelLinear`; under DP attention the attention TP group is 1 per rank, so per-rank KV heads may be 16 not 2; the ring TP split I describe for P/D assumes TP sharding | [R] `dspark_window_ring.py:130` | **medium (unknown until run)** | Check how the drafter's QKV shards under `--enable-dp-attention` (the K3 MLA drafter ran there in endpoints); size ring heads from the drafter's actual per-rank heads; for P/D from a TP1 producer, tp_ratio must reflect the consumer's attention TP. GPU test: DP16 standalone with the drafter + GSM8K + AL. |
| G7 | Drafter acceptance | AL decays with context/cache reuse on our TP8 runs (2.7 -> 1.6 tok/fwd at T=4; model card ~3.1 at 100K) | [M] `runs/20261204T2243Z_solo-repro-spec-lmc200` | **unknown, blocking for perf** | Localize first (prefix cache off; CPU tier off). Likely ring restore on prefix hits; affects every layout. |
| G8 | Decode attention | Opus MLA (endpoints decode optimization) is skipped for sparse builders (`is_sparse`) -> all K3.1 MLA layers run aiter's sparse MLA decode | [R] `atom_opus_mla.py:431,482` | perf only | Measure; a sparse opus path would be new kernel work. |
| G9 | Tuned GEMMs (TP1) | v2 tables cover K3 TP1 shapes; K3.1 adds the fused BF16 q_a/kv_a/index projection (N = 1536+576+128+32) and indexer GEMMs | [R] | perf only | Re-run the endpoints tuner on the new shapes (gemm_tune notes). |
| G10 | Prefill CPU tier | Offload stall under sustained load (NUMA auto: 330 s abandon; unset: 165 s state-save waits in P/D; none in a 1-hour single-node TP8 run) | [M] notes `PREFILL_STATE_OFFLOAD_SLOWDOWN_*` | **open** | Endpoints already runs PP8 with this risk + watchdog; for K3.1 add the ring to the state entry (G5). |
| G11 | Decode prefix reuse (0028) + host tier | Built for K3 MLA+KDA; K3.1 adds index rows (and the ring) to what a reused prefix must keep consistent | [I] | small-medium | Verify with G1/G2 test (second turn of a session through P/D). |
| G12 | Images | The endpoints prefill/decode stacks are Nov 27 ATOM; #4102 is Dec 4 main | [R] | **avoidable** | Port G3/G4/G1/G5 onto the endpoints trees (bind-mount overlays like today's), instead of rebasing the endpoints stack to main. |

## 3. Plan

1. **Decode half, now (2 nodes, 024+027):** standalone DP16/EP16 on the endpoints decode stack with K3.1, no drafter:
   start, gate, GSM8K. Proves G6's base (model on DP16/EP16) and G8's path.
2. **G1 (+G2):** patch + CPU test on the prefill tree; first P/D run 2P(PP8) -> 1D(DP16), no drafter, endpoints images + one
   overlay file. Needs 4 nodes.
3. **G7:** localize the AL decay (short runs; can use 1 node).
4. **G3+G4 port** onto both endpoints trees (overlay), then **G6** (drafter on DP16 standalone), then **G5** (drafter on PP8).
5. Full 2P/1D(16) with DSpark at C=48; then G8/G9/G10 tuning.
