# Draft comments for open ROCm/ATOM PRs that overlap our K3.1 work (not posted; the user decides)

These rows of UPSTREAM_TRACKER.md are not opened as PRs of their own, because an open upstream PR already does the
same thing or owns the same code. The plan is to add our K3.1 evidence to that PR instead. Each section below is the
text to post.

Common setup for every number below:
- Kimi-K3.1 Pro FP4 (`/shared_nfs/huggingface_models/Kimi-K3.1-Pro`) with the Inferact DSpark drafter (e4e6e626).
- MI355X, on the Spur cluster.
- 1 prefill instance, PP8 x TP1 (stage split `12,12,12,12,12,12,12,9`). The decode is DP16 / EP16 over 2 nodes.
- Mooncake P/D. The workload is InferenceX AgentX C=64 with synthetic AL 3.363, run for 1 h.
- The ATOM tree is the endpoints image series over ATOM `e0511571f`, not ATOM main. Each comment says so.

---

## ROCm/ATOM#3697 "state checkpoints: LRU policy for an anchor's first restore (REFRESH / DEMOTE)"

Covers tracker row 12. Our `b79a25533` on `rbrugaro-amd/ATOM:infx/k31-dspark-ep-prefill-sched` implements the same
`ATOM_STATE_CHECKPOINT_DEMOTE_FIRST_RESTORE`, independently, on our tree. We will not open a second PR.

> K3.1 data point for DEMOTE: PP8xTP1 K3.1 prefill + DSpark under P/D, AgentX C=64.
>
> - **Measured problem (FCFS, REFRESH default).** 18.4% of prompt tokens were recomputed. Most of that was
>   prompt-end anchors spent before their session's next turn. 250 checkpoint slots per stage hold at most about 230
>   images, and the inter-turn gap is about 246 s mean.
> - **Replay of the measured arrivals** with an LRU that demotes on the first restore: 4.6% of prompt tokens
>   recomputed, mean TTFT about 15.6 s -> about 4.3 s, at the same slot count (open-loop model).
> - **End to end, the flag inside a larger stack.** AgentX C=64 went from 1,521 to 1,952 out tok/s, prefix-cached
>   from 81% to 90.3%, and TTFT p50 from 7.1 to 2.98 s. The stack also included a balanced PP split, GEMM tables,
>   the DSA/MLA prefill changes and decode MegaMoE work, so this is not an isolated A/B of DEMOTE.
> - Our 7 tests (`TestDemoteFirstRestore`) include the idle-session case: with the flag off, the idle session's unread
>   anchor is evicted; with it on, it survives. They are available if you want them in this PR.
> - We see #4144 (k3-455-dev) fixes the case where a turn files no anchor past its restore. Is that planned for main
>   as well?

Data gap: an isolated DEMOTE on/off A/B at C=64 (P/D, 3 nodes, 2 x 1 h). It needs no code change.

---

## ROCm/ATOM#4335 "Scheduler: busy decode interval, shortest-first admission and a partial-prefill reserve"

Covers tracker row 13 (`ATOM_PREFILL_ORDER=cheap_first`, `f0e5e6b73` on
`rbrugaro-amd/ATOM:infx/k31-dspark-ep-prefill-sched`). `ATOM_SCHED_SHORTEST_FIRST_AGE_S` is the same idea. We will
not open a second PR.

> K3.1 data point for shortest-first: PP8xTP1 K3.1 prefill under P/D, AgentX C=64. 30% of requests need fewer than
> 1k uncached tokens. A step-level replay of ATOM's scheduler on the measured arrivals (budget 8192, partials first)
> gave:
>
> | order | mean prefill residence | p99 |
> |---|---|---|
> | FCFS (today) | 12.9 s | 214 s |
> | cheap first (uncached <= 16K first), aging 30 s | 7.7 s | 172 s |
> | cheap first, aging 120 s | 5.7 s | 107 s |
>
> - Cheap requests went from 11.2 to 2.1 s. Large requests got about 1 s worse.
> - The gain mostly disappears once checkpoint retention is fixed (#3697 DEMOTE), because then recomputes are rare.
> - One difference from our version: a large fresh head that the budget or the pool cannot take was passed (set
>   aside) instead of ending phase 2 with `break`. If #4335's grouping still `break`s at such a head, the cheap
>   requests behind it wait one more step. Happy to share the 8 tests (`TestCheapFirstOrder`: aging,
>   pool-refused head passed, class by uncached tokens).

Data gap: a GPU A/B with #4335's `ATOM_SCHED_SHORTEST_FIRST_AGE_S` on our config (P/D, 3 nodes).

---

## ROCm/ATOM#4061 "[Kimi-K3.1] DCP sparse prefill: ... device whole-row work plan"

Covers tracker row 5 (`66705fca1` + pin fix `4a865b7b1` on `rbrugaro-amd/ATOM:infx/k31-dspark-ep-prefill-mla`):
`plan_whole_rows` for dcp=1, behind `ATOM_MLA_PREFILL_DEVICE_PLAN`. We will offer it as a dcp=1 follow-up after #4061
lands, not as a competing PR. Our planner does not reproduce aiter's plan: it never splits a row, and it optionally
deals rows XCD-major. #4061's planner reproduces aiter's plan exactly.

> dcp=1 data point (K3.1 PP8xTP1 prefill, sparse MLA prefill, MI355X, synthetic overlapping top-k, L2 flushed,
> medians of 30). µs per layer for the kernel, and µs per step for the plan:
>
> | T rows | asm + aiter plan | opus + aiter plan | opus + device plan (never split, XCD-major) | aiter plan | device plan |
> |---|---|---|---|---|---|
> | 8192 | 2681 | 2105 | 1937 (-8.0% vs opus) | 1376 | 17.0 |
> | 16384 | 5369 | 4256 | 3901 (-8.3%) | 2707 | 17.2 |
>
> - Not bit-identical to aiter's plan, which splits about 3% of rows. Device plan vs aiter plan: max|diff| 2.5e-3
>   at 8192 rows; the error against an fp32 reference is the same, 1.76e-3.
> - At dcp=1 `whole_row_plan_rows_per_cu` must allow rows longer than `kv_granularity`, because a K3.1 row has 2048
>   keys. We charge `ceil(len/16)+16` blocks a row.
> - Once #4061 lands we would like to add the dcp=1 path on top of its writer, behind a flag. Comments welcome.

Data gap: a serving A/B (prefill single node is enough: PP8 standalone, 100K/300K prompts) of
`AITER_MLA_USE_OPUS=1` with and without `ATOM_MLA_PREFILL_DEVICE_PLAN=1`, plus a GSM8K gate. It needs a full 8-GPU
node, so it is out of the 2-GPU budget of this pass.

---

## ROCm/ATOM#4102 "[Kimi-K3.1] Run the released DSpark drafter: sliding-window GQA with its KV in a window ring"

Covers tracker rows 1, 2 (ring under PP) and 15b (fused ring prep). All three build on #4102's ring, which was
restructured today (head `9432e271b`: `WindowRingPlanner`, main's `DraftWindow`). Our commits were made on
`4f1c6cb79` and no longer apply. We will rebase them onto #4102 once it settles or merges, and open them as follow-ups.

> We run this PR's drafter under Mooncake P/D. The ring's K/V and tag planes are published as slot regions after the
> KDA state, the ReplaySSM cursor keeps its index, and the ring is bound as `per_request_state` so that
> `lmcache_offload`'s dense codec skips it. Results on #4102 @ `4f1c6cb79`:
>
> - TP8 -> TP8 (DCP8) P/D: GSM8K 0.9925, AL 4.3 at T=4.
> - PP8 prefill -> DP16/EP16 decode (ring on the last stage only): GSM8K 0.9925.
> - AgentX C=64 over 24 GPUs: 1,952 out tok/s.
>
> - Branch (on the old head): `rbrugaro-amd/ATOM:infx/k31-dspark-ring-pd`.
> - Would you take P/D in this PR, or should we follow up after it merges?
> - Also: `prepare_ring_block` runs about 35 small torch kernels per decode step. One Triton launch does the same
>   work in about 19 µs instead of about 306 µs per step, eager, bitwise equal (`ATOM_K3_DSPARK_FUSED_RING_PREP`). We
>   will port it to `WindowRingPlanner` after the merge.

---

## ROCm/ATOM#3896 "Kimi-K3.1 KDA prefill: paged FlashKDA state, aiter tile conv, checkpoint split" (and #3922)

Covers tracker row 17 (`ATOM_CAUSAL_CONV1D_TILE`, `f33686fe1` on `rbrugaro-amd/ATOM:infx/k31-kda-conv1d-tiles`). #3896
moves the K3.1 KDA prefill conv to aiter's token-tile conv and drops ATOM's copy. Measured below, that is 2.2x
faster than our tile flag, so row 17 is dropped as a PR. #3922 (draft) also rewrites `causal_conv1d.py`.

> K3.1 data point for this PR's switch to aiter's tile conv. Setup: K3.1 TP1 KDA prefill conv (36864 channels as a
> strided slice of the fused in_proj, width 4), MI355X, `rocm/atom-dev:nightly_202612071510` (aiter `e62e1a7e3`).
> Times in us:
>
> | tokens | ATOM `causal_conv1d_fn`, 8x256 tile (today) | ATOM, 32x512 tile | aiter `causal_conv1d_split_qkv_triton_tile_fn` |
> |---|---|---|---|
> | 1 x 8192 | 597 | 457 | **209** |
> | 4 x 2048 | 594 | 467 | **218** |
> | 1 x 16384 | 1113 | 836 | **417** |
>
> - aiter's tile conv is 2.8x faster than today's path and 2.2x faster than ATOM's kernel with its best tile.
> - It is not bitwise equal to ATOM's row kernel: max |diff| is 0.0625 on bf16 outputs (one bf16 ulp for values
>   between 8 and 16; we did not analyse it further).
> - We had a small PR ready that only widens ATOM's tile (`ATOM_CAUSAL_CONV1D_TILE`). We are dropping it in favour of
>   this PR. +1 to landing it.

Data gap: none for the conv itself (measured above). Still open: the end-to-end K3.1 prefill effect of #3896 as a
whole (paged FlashKDA state, checkpoint split), which needs one 8-GPU prefill node.
