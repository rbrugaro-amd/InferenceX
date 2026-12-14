# Kimi-K3 mono decode behind a TP8/DCP8 Mooncake consumer (2026-12-10)

Question: why the TP8/DCP8 P/D decode logs `Kimi-K3 mono decode off: KV connector mooncake`
(run `runs/20261210T0146Z_k31-tp8dcp8-1p2d-c64-1h`), and how much work it takes to turn mono on.
This was a code-only investigation; no GPU jobs were run.

## TL;DR

- **Two blockers, not one.**
  1. The connector guard refuses a Mooncake consumer when decode CP > 1. That guard is **conservative**: a K3 DCP
     consumer queues no GPU work of its own, the same as a DCP1 consumer that mono already serves. Fixed behind
     `ATOM_K3_MONO_DCP_PD_DECODE` (default off).
  2. Our decode quantizes `in_proj`, `o_proj` and the shared experts with online `ptpc_fp8`. This tree's mono kernels
     read only bf16 there, so even with the guard lifted the runner refuses at bind:
     `Kimi-K3 mono decode off: layer 1 in_proj is torch.float8_e4m3fn`. The 117 standalone run (no connector) logs
     exactly this, `runs/20261210T0420Z_k31-tp8dcp8-solo-graphs-profile/solo0/server.log:1015`.
     - Fixed upstream by ROCm/ATOM#2980 (main `a920ea32e`, merged 12-08: "read FP8 dense projections in place").
     - It is backported unchanged and cherry-picks cleanly onto our base.
- **The 117 "mono on" step times are not mono.** 22.8 / 27.0 / 34.9 ms at B = 4 / 8 / 16 were measured with mono
  refused at bind (the line above). The mono indexer was off too (`wq_b torch.float8_e4m3fn-per_Token`). Only the mono
  LM head was on, and the P/D decode runs it as well. B=16 is 80 rows, past the 64-row cap, so it could never be mono.
  - That 2.7-7.6 ms delta is the gap between a standalone decode and the P/D decode, not mono. See "Gain".
- **Branch:** `infx/k31-tp8dcp8-mono-decode-pd` on rbrugaro-amd/ATOM, off `2316b3a7a` (the commit
  `src/atom-k31-ring-pd` runs). Two commits:
  - `910876df8`: backport of #2980.
  - `7f5d7675e`: the env-gated connector guard, with tests.
- **Decode tree:** `src/atom-k31-ring-pd-mono`, a detached worktree at `7f5d7675e`.
  - Selected per run (decode nodes only) with `MONO=1` in `driver/launch_tp8dcp8.sh`, or with `DECODE_ATOM_SRC`.
  - Prefill keeps `src/atom-k31-ring-pd`.
- **Expected gain:** about −2.5 to −4.5 ms a step (−8 to −15 %) at 4-12 running.
  - Zero at 13-16 running: 5 rows a request, so 65-80 rows, past the 64-row cap. That was 13-22 % of samples in the
    C=64 run.
  - Not yet measured on our config: the validation plan below measures it first.

## 1. What K3 mono decode is

`atom/models/kimi_k3/mono/` (ported from vLLM PR #60683, `vllm/models/kimi_k3/amd/mono`, the "kdamoe" path vLLM
logs as "moe chain on 92/92 MoE layers"). After load, `install_mono_decode` wraps the model
(`dispatch.MonoDecodeModel`). Each decode or verify step is routed either to the mono runner or to the production forward.

- **K1, one launch per KDA layer (69 layers).** It covers the attention seam through the KDA recurrence: AttnRes mix,
  norm, the fused `in_proj` GEMV (q/k/v/g, `f_a`, beta), the short conv with rollback window, the KDA recurrence
  (per-token snapshot slots, or under ReplaySSM checkpoint + (k, u, g) records), and the gated norm.
  - It replaces about 8 kernels a layer: `_attn_res_fused`, `add_rmsnorm_quant`, in_proj GEMM, `_causal_conv1d_update`,
    `_replayssm_kda_fwd`, `_rmsnorm_gated_fp8`, …
- **K2, one launch per layer (all 93; on the 24 MLA layers after the production attention).** It covers `o_proj` plus
  its TP all-reduce (in-kernel, over HIP IPC peer mailboxes), the MLP seam, and the latent MoE.
  - The latent MoE is: router (sigmoid + renormalize baked in), latent down/up projections, top-16 of 896 experts
    (MXFP4, TP-sharded intermediate 384), 2 shared experts and the reduce.
  - It replaces the MoE chain (`gemm1/gemm2 a4w4`, `sort_quant`, `topk`, `situv2_and_mul_quant`, bf16 latent GEMMs,
    the shared-expert GEMMs on the alt stream) and the two `lamportAllReduce`s a layer.
- **The DSA indexer's mono launch, one a DSA layer (`atom/mono/dsa_indexer`).** It runs the q GEMV, scoring and top-k
  over the rank's own keys under DCP = TP.
  - It needs bf16 `wq_b`, so it is off on our quant config.
- **The mono LM head (`atom/mono/lm_head`)** is separate and already on in every run ("mono LM head bound").
- **How the kernels run.** They are persistent, all-resident grids of `BLOCKS = 256` CTAs, one per CU (gfx950 only).
  - Stages hand off through mailboxes; ranks hand off through peer memory. Every CTA spins on others, so a kernel on
    another stream that holds CUs can wedge them (ROCm/ATOM#3369; #3350 added a poll backoff as mitigation).
- **Step shape.** A step must be uniform: a plain decode (1 row a request) or a DSpark verify (qlen = drafts + 1;
  5 for us), with no prefill rows, no state fork, and at most `MAX_ROWS = 64` rows (16-row token groups past 16).
  - The kernels are built per (rows, qlen) on first use and captured inside the FULL cudagraph for each capture size
    within the cap. Wider steps decline to production and are logged once per width.
- **Graph/mode needs:** FULL cudagraph (the CLI default; TR_HYBRID is refused), level ≠ DYNAMO_AS_IS, TP8 exactly.
- **K1/K2 weight dtypes:** bf16 for `in_proj` / `f_b` / `o_proj` / shared experts before #2980; FP8 E4M3 with
  per-row scales accepted after #2980.

## 2. Where it is enabled or refused, and why

`config.config_refusal` returns the first failing check. `deployment.common_refusals` and `resident_grid_refusals` are
shared with the other mono models. Any refusal logs `Kimi-K3 mono decode off: <why>` and keeps the production path.

| Check (message) | Why | Origin |
|---|---|---|
| `switched off` | `ATOM_MONO_ENABLE=0` | #2535 `53cbd6415` |
| `arch gfx…` | The persistent kernels are gfx950 code (wave64, MFMA, permlane32). | #2479 `08735170a` |
| `<shard error>`, `TP n not in (8,)`, `expert parallel`, `DP > 1`, `DP attention n not in ()` | Every width (12 heads, 384/768 intermediate, 896 latent-up rows) is baked for TP8. K3 `Dims` has no DP-attention form. | #2535, #2688 `9a0a5202b` |
| `PP > 1`, `prefill CP or Ulysses SP`, `TP group spans nodes (HIP IPC peer memory)` | One TP group on one node, with peer mailboxes over HIP IPC. | #2479 / #2688 |
| `decode CP` | Not applied to K3 (`refuse_decode_cp=False`): K1/K2 run no attention, and the DSA indexer launch is written for DCP = TP. | #2871 `99ebf633a`, #3042 `cad765411` |
| `decode TBO`, `prefill TBO` | The dispatcher wraps a model that `UBatchWrapper` already wrapped. | #3510 `a21556a79` |
| `plugin mode` | vLLM/SGLang plugins build their own config. | #2535 |
| `rollout weight updates…` | Mono caches dequantized copies that a weight sync cannot reach. | #3736 `83865cfa5` |
| `DYNAMO_AS_IS compilation…` | `fullgraph` breaks on `data_ptr()`. | #2617 `f324de48a` |
| `TR_HYBRID cudagraph` | Never measured under TR_HYBRID; kept until there is a run to point at (comment in `config.py`). | #2535 |
| `n CUs, the kernels need 256` | A spin wait only progresses while every CTA is resident. | #2871 |
| **`KV connector <name>`** | A connector's copy kernels on another stream can hold CUs and wedge the grid. K3 admits `lmcache_mp`, plus `mooncake` for a `kv_consumer` **without decode CP**. | #2786 `2b4ed1e25` (admit list from #2610) |
| `ATOM_GDN_SSM_DTYPE=…` | K1 updates the recurrent state in place as fp32 or fp16. | #2945 |
| hidden / heads / head dim / conv / gate / AttnRes block / experts / top-k / intermediate / shared / latent / norm / scaling / groups | Model widths and features baked into the kernels. | #2535 |
| `router activation`, `router does not renormalize` | The route stage bakes in sigmoid + renormalize; this is a latent guard against a silently different model. | #2535 / follow-ups |
| `SiTU beta`, `SiTU linear beta` | Activation constants baked in. | #2535 |
| `not DSpark`, `speculative width past the 16-token query` | Only DSpark verify is built; K1 tiles at most 16 tokens a request. | #2659 `11cdb8c48`, #2871 |

Runtime refusals happen after `config_refusal`. They are raised as `MonoUnsupported` at the first eligible step
(collective on every rank), and the deployment stays on production:

- weight binds (`weights.py`: dtype, shape, layout; e.g. `layer 1 in_proj is torch.float8_e4m3fn`);
- state pools (`runner._conv_state` / `_recurrent_state`);
- aux taps (`bind_aux_taps`: the DSpark drafter's capture buffers and extract);
- FlyDSL import.

Per-step declines (`declined a step: …`) cover prefill rows, mixed plain/spec rows, a state fork, more than 64 rows,
and TBO micro-batches. The DSA indexer has its own `routing_refusal`: `wq_b` must be bf16; DCP must equal TP with
interleave 1.

## 3. The Mooncake consumer under DCP

### What #2786 says

PR #2786 (wanzhenchn, merged 2026-11-14) first admitted a Mooncake P/D decode. Its commit message and the
`_served_connectors` docstring give the reasoning:

> "A Mooncake kv_consumer queues no GPU work of its own for K3: its receives are NIC writes into the paged KV and state
> pools, and the only consumer kernels (the slot scatter, the DCP landing pool) are for DeepSeek-V4 and DCP decode.
> … A Mooncake decode running CP stays refused: mono has never served one behind a connector."

In the review thread the author repeats it: "A Mooncake decode running decode CP stays refused … Mono has never served
one behind a connector." Validation for the DCP1 case was the CI cell 1P(TP8EP8) → 1D(TP8 DSpark7), GSM8K 0.9629 at C1.
That cell fails if the decode ever logs `mono decode off`.

So the DCP refusal was kept on **lack of testing**, plus the general worry about the DCP landing scatter.

### Every DCP-specific path, checked against our tree (`2316b3a7a`)

| Concern | Finding | Breaks mono? |
|---|---|---|
| **DCP landing pool + scatter kernel** (`mooncake/landing.py`; scatters READY slots on its own stream: a real copy kernel beside mono, the #3369 hazard) | `mla_landing_configured` needs `plain_mla_model`, i.e. `attn_family == Family.MLA`. K3.1's text config is `model_type: kimi_linear`, so `Family.KIMI_MLA`. Also `_build_landing()` returns None whenever the backend publishes slot regions, and K3's KDA state does. **A K3 consumer never builds it.** | No |
| **Slot scatter** (`tt.scatter_slot`, `_complete_recv`) | Only DeepSeek-V4 (`deepseek_v4_attn.py`) supplies one. `kimi_mla_gdn_attn` supplies none. | No |
| **DSA index-cache staging gather** (`index_staging.py`, `gather_dcp_preshuffled_index_pages`) | Producer-side only (`aiter_mla.py`: built when `dcp_world_size == 1 and mooncake_pd_producer_configured`). It runs on the producer's send-worker streams. | No (decode side) |
| **KV layout / page table under DCP** | The producer plans the DCP split (`_consumer_dcp_plan`, `_dcp_token_descriptors`). It RDMA-writes each decode rank's token rows into that rank's pages. Mono never reads the MLA paged cache: MLA attention stays on production, and K2 only merges its partials. | No |
| **Received-block registration** | `register_kv_caches` registers KV, slot regions and the ring with the NIC at startup. It is the same code with and without DCP, and makes no GPU launch. | No |
| **State slot layout** (KDA conv/recurrent, ReplaySSM checkpoint, DSpark window ring) | Slot regions are addressed by state slot. With TP8 → TP8 the per-head split is 1:1 (`_verify_producer` checks slot sizes). K1 reads the same pools in place that production reads. DCP does not shard KDA state: "KDA keeps the complete token sequence on every rank". | No |
| **Async KV arrival / partial blocks** | A request is scheduled only after `_complete_recv`. The write fence is an event recorded on the compute stream and polled from a host thread (`_wait_write_fences`), with no kernel. Writes by the NIC are not stream work. This is identical for DCP1, which mono already serves. | No |
| **Prefix reuse, suffix-only receive** (#4114 "a receive writes only pages D owns") | It changes which pages the producer writes; mono does not read them. State still arrives as a whole slot. | No |
| **Drafter ring** (`c9d33bc74`, `5f707f03b`) | A per-request-state slot region, a NIC write. Mono's drafter interaction is the aux-tap buffers (`bind_aux_taps`), unchanged. | No (tap compatibility of the #4102 K3.1 drafter is unverified on GPU; a runtime refusal would say so) |
| Other side streams in a decode (`async_copy_stream`, K3 `alt_stream`, prefill/decode CU-mask streams) | Present in every deployment, including the validated no-connector TP8/DCP8 mono run and the DCP1 P/D CI cell. They have nothing to do with the connector or DCP. | Same as today |

**Verdict:** a conservative guard, not a real incompatibility. The residual risk is the #3369 class (resident grid next
to another stream's copy kernel). The DCP consumer adds no such kernel for K3, so its exposure equals the DCP1 consumer
that upstream already serves.

## 4. Upstream status

- **ROCm/ATOM main (`9a59c3c08`, fetched 12-10).** `_served_connectors` is unchanged: DCP decodes behind Mooncake are
  still refused. Nothing on main or in open PRs relaxes it.
  - Searched: "mono mooncake", "mono dcp", "mono connector", "k3 mono", "resident_grid".
  - Related but not lifting it:
    - #3369 (open issue: mailbox stalls next to copy kernels, root cause open);
    - #3350 (merged: poll backoff `ATOM_MONO_POLL_SLEEP_UNITS=16`);
    - #2604 (open: high-priority compute stream).
- **Relevant upstream change for us: #2980 (`a920ea32e`, merged 12-08).** K1/K2 read FP8 `in_proj` / `f_b` / `o_proj` /
  shared experts in place.
  - Upstream measured: decode −5.1 % ITL vs bf16 planes, K1 −27 %, 5.3 GiB less weight a rank, no GSM8K change.
  - The agentic recipe dropped its bf16 exclude list with it.
- **Open K3.1 mono perf PRs** (not needed for enablement): #3895 (K1/K2 hand-offs), #4181, #4244, #4334, #4365, and
  #3006 (merged 12-10: MLA post/prep folded into K2).
- **The upstream agentic recipe runs mono only at C1**, "the other bands have not been measured with it on". The K3.1
  recipe reports TP8/DCP8 aggregated mono **+12 % at C64** (2713 → 3038 tok/s). With DSpark k7, C1/C4/C8 gained
  +75 / +47 / +17 %.
- **Our DP16 decode** (`runs/20261210T0017Z_k31-1p-fullstack-gtttier-hiprio-c128-1h`) logs
  `Kimi-K3 mono decode off: DP attention 16 not in ()`.
  - K3's `Dims` has no DP-attention or EP form (`common_refusals(..., supported_dpa=())`), so the ADP16/EP16 decode has
    never had mono, with or without a connector.
  - Its refusal is structural (kernels baked for TP8), unlike the DCP8 one. Nothing carries over from DP16.

## 5. Gain estimate

### The 117 numbers are not a mono measurement

The 117 standalone numbers (22.8 / 27.0 / 34.9 ms at B = 4 / 8 / 16, 100K context) had **mono refused at bind** (§TL;DR).
The production path ran every step, so:

- they measure standalone vs P/D on the same production path, not mono;
- the 2.7-7.6 ms is worth a separate look. Candidates:
  - fixed 100K context vs the trace's contexts;
  - P/D step time derived from client tok/s (includes non-forward time);
  - consumer threads;
  - `max-num-batched-tokens` 8192 vs 256.

### From the code and the B=8 profile

Profile: `runs/20261210T0420Z…/analysis/dec_b8_rank0_explore.txt`, 72 steps, 30.5 ms of kernels a step. What K1 + K2
replace adds up to about 24 ms a step:

- MoE chain: gemm1 4.5, gemm2 2.3, latent bf16 GEMMs 3.5, sort/topk/act 1.7;
- dense FP8 GEMMs: 3.8 (half on the alt stream);
- all-reduces: 3.3;
- AttnRes: 1.7;
- KDA: about 2.4.

The rest (about 6 ms) stays on production: MLA attention, the DSA indexer, the drafter.

Mono's measured ratios on K3, against a production path that also ran bf16 there:

- −25.7 % target forward at 8 rows and −17.4 % at 16 (`config.py` history);
- +17 % throughput at 64 rows (C8 k7);
- +12 % at C64 plain decode.

Our production already runs those GEMMs FP8, so the relative gain is smaller. #2980 recovers part of it (K1 −27 %
with FP8 planes).

| Running | Rows | Today (P/D, derived) | Expected with mono | Note |
|---|---|---|---|---|
| 4 | 20 | 25.5 ms | −3 to −4.5 ms | small widths gain most |
| 8 | 40 | 32.2 ms | −3 to −4 ms | |
| 12 | 60 | 36.8 ms | −2.5 to −4 ms | |
| 13-16 | 65-80 | 42.5 ms (16) | 0 | declined: > 64 rows |

- **Mono indexer** (decode `wq_b` bf16, override `-mono-ix`): another −0.5 to −1 ms. The indexer kernels are about
  2 ms a step at B=8.
- **End to end:** ITL 10.35 → about 9.3-9.6 ms. The C=64 run is prefill-bound, so output tok/s might gain +3-6 %.
  Treat this as an inference until the A/B below runs.
- **Memory:**
  - K2 on the MLA layers dequantizes about 1.4 GB a rank of latent-MoE weights outside the KV budget, plus about 10 MB
    of peer buffers.
  - Decode GMU 0.90 leaves about 28 GB a rank, so this should fit next to the GEM pool. Unverified.

## 6. What was implemented

### ATOM branch `infx/k31-tp8dcp8-mono-decode-pd`

Pushed to `github.com-rbrugaro-amd:rbrugaro-amd/ATOM` as a new branch. No PR. Worktree:
`scratch/atom-k31-mono-pd`; base `2316b3a7a`.

1. **`910876df8` feat(k3-mono): read FP8 dense projections in place (#2980).** A verbatim cherry-pick of
   `a920ea32e` (original author kept, `cherry picked from` trailer), with no conflicts. 22 files.
   - K1/K2 FP8 (`w8`) GEMV path, `kda_plan.py`, `plan/preshuffle.py`.
   - `weights.py` binds FP8 planes.
   - MLA `forward_core` keeps the gated core bf16 for K2.
   - Its tests.
2. **`7f5d7675e` feat(kimi-k3): serve mono decode behind a Mooncake P/D decode with decode CP
   (`ATOM_K3_MONO_DCP_PD_DECODE`).**
   - `envs.py`: new flag, default `0`. Also documented in `docs/environment_variables.md`.
   - `kimi_k3/mono/config.py::_served_connectors` admits `mooncake` for a `kv_consumer` when DCP == 1 or the flag is
     set. The docstring records why (§3).
   - The shared `resident_grid_refusals` is untouched, so every other mono model and the DSA indexer dispatch keep
     refusing.
   - Tests (CPU-only), in `tests/models/test_kimi_k3_mono_config_refusal.py`:
     - default DCP8 still refused;
     - flag serves DCP1 and DCP8;
     - flag admits no producer / MoRIIO / `multi`;
     - the shared refusal is unchanged.
   - Test in `tests/test_pd_mla_landing.py::test_a_kimi_k3_dcp_decode_lands_nothing`: a K3 DCP8 consumer reserves and
     builds no landing pool. This pins the assumption the flag relies on.
   - black/ruff clean; py_compile OK.
   - **Not executed: no pytest on the shared login node.** Run on a node (plan step 0).

### Workspace (`/shared_nfs/rbrugaro/infx_k31_atom`)

- **`src/atom-k31-ring-pd-mono`:** a detached worktree of `atom/` at `7f5d7675e`. Prefill keeps `src/atom-k31-ring-pd`.
  The two trees differ only in mono code, `kimi_k3/model.py`'s K2 core helper, `envs.py` and tests. Nothing on the P/D
  wire changes.
- **`driver/serve.sh`:** optional `$RUN_DIR/DECODE_ATOM_SRC`. For nightly1204 decode nodes it mounts that tree's
  `atom/` instead of `ATOM_SRC_NIGHTLY`. Absent means unchanged.
- **`driver/launch.sh`:** env `DECODE_ATOM_SRC`, written to the run dir. Recorded in `SOURCES` and `IMAGE_LABEL`
  (`|decode-atom@<sha>`). nightly1204 only.
- **`driver/launch_tp8dcp8.sh`:** `MONO=1` sets `DECODE_ATOM_SRC=src/atom-k31-ring-pd-mono`, and `OVERRIDE` defaults to
  the `-mono` override. Unset means current behaviour.
- **`overrides/nightly-tp8dcp8-1p2d-gtttier-c64-mono.yaml`:** the C64 override plus decode
  `ATOM_K3_MONO_DCP_PD_DECODE=1`, with name suffix `-mono`.
- **`overrides/…-mono-ix.yaml`:** the same, plus decode `online_quant_config` excluding `*indexer.wq_b*` (for the mono
  DSA indexer).
- **`driver/dp_solo_plan.py` / `dp_solo_launch.sh`:** `FIRST_ONLY=1` keeps one TP8/DCP8 decode instance.
  `KEEP_CONNECTOR=1` keeps its Mooncake consumer: requests without remote-prefill params prefill locally, so the consumer
  is built but moves no KV. `SOLO_PREFILL_IPS` / `SOLO_DECODE_PAD` are placeholder IPs, so a 1P2D plan renders.
  `DECODE_ATOM_SRC` is passed through.
  - Checked by rendering to /tmp: the decode gets the flag, connector and TP8/DCP8 client env; the prefill does not.

## 7. Validation plan

`$W=/shared_nfs/rbrugaro/infx_k31_atom`. Use free allocations, not node 117 while the profiling agent holds it.

### Step 0: unit tests (CPU, any allocation, not the login node)

```bash
cd $W/scratch/atom-k31-mono-pd && python -m pytest -q \
  tests/models/test_kimi_k3_mono_config_refusal.py tests/models/test_kimi_k3_mono_dense_bind.py \
  tests/models/test_kimi_k3_mono_build_plan.py tests/models/test_kimi_k3_mono_mla_k2.py \
  tests/models/test_kimi_k3_mono_layouts.py tests/test_mono_gemv_w8.py tests/test_mono_plan.py \
  tests/test_pd_mla_landing.py -k "not gpu"
```

Run it in the nightly image with the tree mounted, as serve.sh does, so the imports match.

### Step 1: one node, standalone TP8/DCP8 decode with the Mooncake consumer built (no transfers)

```bash
cd $W && FIRST_ONLY=1 KEEP_CONNECTOR=1 SOLO_PREFILL_IPS=192.0.2.1 SOLO_DECODE_PAD=192.0.2.3 \
  DECODE_ATOM_SRC=$W/src/atom-k31-ring-pd-mono \
  CONFIG_KEY=kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg SRT_RECIPE=override_1p3d_tp8_c48 IMAGE_PROFILE=nightly1204 \
  LOCAL_OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-gtttier-c64-mono.yaml SYNTHETIC_AL=off \
  DECODE="<runner>:<ip>" CONC=8 GSM8K_N=400 CLIENT=0 bash driver/dp_solo_launch.sh k31-tp8dcp8-mono-solo
```

`max-num-batched-tokens` 256 prefills slowly, but GSM8K prompts are about 1K tokens.

**Pass when the decode log shows all of:**

- `Kimi-K3 mono decode wrapper installed (TP8)`;
- **no** `Kimi-K3 mono decode off: …`;
- `declined a step` only for `prefill` and `> 64-row` widths;
- solo_arm's gate PASS and GSM8K ≥ 0.95 at real AL;
- no hang. A wedge shows as the step stopping with GPUs at 100 %. If it hangs, rerun with `ATOM_MONO_DEBUG=1
  --enforce-eager` to get named mailbox records.

**Then the decode-step A/B** at fixed batches B = 4 / 8 / 12, 100K context, synthetic AL 3.363:

- Use the profiling agent's `driver/ppbench/prefill_profile_bench.py <host:port> <out_dir> decode`, the client behind
  `bench/decode_b*.json`.
- Mono arm: the server above. Off arm: the same tree and server with `LOCAL_OVERRIDE` set to the non-mono C64 override
  (the flag unset, so `KV connector mooncake` refuses).
- Expect −2.5 to −4.5 ms a step at B ≤ 12, and nothing at B = 16.
- Optionally repeat with `…-mono-ix.yaml` (check `Kimi-K3 mono indexer off` is gone) for the indexer increment.

**If the bind still refuses something:**

- The log names the tensor.
- Fallback without #2980: add `*self_attn.in_proj*`, `*self_attn.o_proj*`, `*shared_experts.gate_up_proj*` and
  `*shared_experts.down_proj*` to the decode `online_quant_config`. That is bf16, about +5 GiB a rank.

### Step 2: P/D on the real layout with the GSM8K gate, then the hour

```bash
cd $W && MONO=1 PREFILL="<p0>:<ip>" DECODE="<d0>:<ip> <d1>:<ip>" RUN_LABEL=k31-tp8dcp8-c64-mono \
  setsid nohup bash driver/launch_tp8dcp8.sh > /tmp/k31-mono-launch.out 2>&1 &
```

- **Phase A: real-AL GSM8K 400 gate, minimum 0.95** (baseline gate on this tree: 0.9925).
  - Both decodes must log the wrapper and no `mono decode off`.
  - Grep that `[PD-LANDING]` never appears on the decodes: no landing pool.
- **Phase B: synthetic AL 3.363, AgentX C=64 for 1 h.**
- **Compare with `runs/20261210T0146Z_k31-tp8dcp8-1p2d-c64-1h`:**
  - step time at equal running via `notes/tp8dcp8/gap_stepfit.py`;
  - ITL p50 (10.35 ms) and out tok/s;
  - also check for decode stalls (snapshot_loop / diag).
- **Stop criteria:**
  - any decode hang: GPU busy with no step progress for 60 s, so check `diag.out`;
  - GSM8K below 0.95.
  - Then fall back to `MONO=0`, the current behaviour.

### After a pass

- Keep `ATOM_K3_MONO_DCP_PD_DECODE=1` in the TP8/DCP8 overrides.
- Upstream candidate: commit 2, rebased onto main, where #2980 already is, with the P/D numbers as evidence. Ask
  whether the flag can become the default (drop the DCP condition).
- Separate follow-ups:
  - the 64-row cap vs 16 × 5-row verifies (13-22 % of steps);
  - the standalone vs P/D 2.7-7.6 ms step gap from the 117 measurement.

## 8. GPU validation, 2026-12-10 05:1x UTC (node 117, nightly image)
- Step 0: `tests/models/test_kimi_k3_mono_config_refusal.py tests/test_pd_mla_landing.py` in the nightly image with
  src/atom-k31-ring-pd-mono mounted: **181 passed** (the other mono test files of the list were not run).
- Step 1 (`runs/20261210T0517Z_k31-tp8dcp8-mono-solo`, one-node TP8/DCP8 decode with the Mooncake consumer built,
  `-mono` override): all 8 ranks log `Kimi-K3 mono decode wrapper installed (TP8)`, no `mono decode off`; `mono indexer
  off` as expected without `-mono-ix`. Smoke answer correct ('391'). **GSM8K 5-shot greedy 0.9900 on 400, 0 errors**, no
  hang, no tracebacks. Declines: only `65 rows > the 64-row buffers` (7) and prefill steps (40 total declined lines).
  The solo prefill gate reported STALL on r2_16x8k (16 x 8K prompts) only because this decode config prefills at
  ~900 tok/s (max-num-batched-tokens 256); the server stayed live.
- Not done (node expired): the mono on/off decode step-time A/B and the `-mono-ix` variant. Next allocation: run them
  with a server whose max-num-batched-tokens allows a 100K-context prefill (or prefill via a P/D producer).

## 9. Correction to §8, root cause, fix (r2b), D3 A/B (2026-12-10 08:3x UTC, node 241)

**§8 was wrong: mono was never on.** `runs/20261210T0517Z_k31-tp8dcp8-mono-solo/decode0/server.log:1299` logs
`Kimi-K3 mono decode off: layer 1: in_proj and f_b_proj are not both bf16 or both FP8` on all 8 ranks at 05:22:08,
during CUDA-graph capture. The wrapper installs at load; the runner binds lazily at the first eligible step
(`LazyRunner`), so a grep for "wrapper installed" taken before capture looks like a pass. The 0.990 GSM8K there is the
production path. The r2 run (`20261210T0803Z_…-mono`) failed the same way; #3622 / #3628 / #4226 / MNBT are not involved
(the r2 commits do not touch quantization or the mono binder).

**Root cause.** Our decode `online_quant_config` (`ptpc_fp8`) excludes `*self_attn.f_b_proj*`, inherited from the
DP-attention configs (upstream `models_atomesh.yaml`: an unsharded 128 -> 12288 f_b has no FP8 GEMM config). So in_proj
is per-token FP8 and f_b is bf16. After #2980, K1 had a single `w8` flag for both, and `weights.bind_kda` refuses the
mix. Upstream documents this: `recipes/Kimi-K3.md` says in_proj and f_b_proj must share one format, and its TP8 recipe
does not exclude f_b_proj. Upstream main (`f2d991dfc`) is unchanged here.

**Fix: K1 reads a bf16 f_b next to an FP8 in_proj.** I kept f_b bf16 rather than quantizing it to match in_proj. With
f_b bf16, #3628's fused KDA decode (`plain_fb`) still serves the steps mono declines (65-80 rows). The log confirms it:
`Fused KDA one-wave guard: at most 21 padded requests`. It also needs no override change and leaves the production
numerics as they are.
- ATOM branch `infx/k31-tp8dcp8-decode-r2b` = `b428fdc90` + `509f876c2` "feat(k3-mono): K1 reads a bf16 f_b next to an
  FP8 in_proj", pushed to rbrugaro-amd/ATOM.
  - It adds `KdaPreBuild.fb_bf16` (symbol `fb`, default False, so existing builds are unchanged).
  - f_b's loads, offset and scale (`fb_loads`, `fb_offset`, `gates_compute`) follow `fb_w8 = w8 and not fb_bf16`.
  - `k1_constants` sets it where in_proj has a row scale and f_b has none.
  - `bind_kda` refuses only an FP8 f_b next to a bf16 in_proj.
  - The recipe doc is updated.
- Tests, in the nightly image on 241:
  - 161 CPU tests pass. Files: kimi_k3 mono dense_bind / build_plan / config_refusal / layouts / plan / max_rows, plus
    test_mono_gemv_w8 and test_mono_plan. black and ruff are clean.
  - GPU: the new `tests/models/test_kimi_k3_mono_fb_bf16_twin.py` passes. The `fb_bf16` build is bit-equal to the
    all-FP8 build whose f_b plane holds the same E4M3 values with unit scales, for a decode and 5-row and 8-row
    verifies. The fp16-state twin also passes: 8 GPU tests in total.
  - Option not taken: drop the f_b exclude (both FP8, no code). It costs the #3628 fused path on declined steps.
- Serving tree: `src/atom-k31-tp8-decode-r2b`, detached at `509f876c2`.
- `notes/tp8dcp8/validate/d3_mono_solo_decode.sh`:
  - `D3_DECODE_SRC` picks the decode tree (default `$DECODE_R2`).
  - The mono PASS now also requires `Kimi-K3 mono decode on`, which is logged once the runner has bound.

**D3 mono arm** (`runs/20261210T0833Z_k31-tp8-d3-mono-solo-mono-r2b`, override `…-c64-r2-d3bench.yaml`, MNBT 8192):

- Verdict PASS. Startup and declines:
  - 8/8 ranks log `Kimi-K3 mono decode on`, and there is no `mono decode off`.
  - Steps are declined only for prefill and for 65/70/75/80 rows.
- Accuracy: smoke '391', gate PASS, **GSM8K 0.9950** (400, 0 errors), no hang.

The table compares it with the off arm `runs/20261210T0814Z_k31-tp8-d3-mono-solo-off`: same override family, flag
unset, GSM8K 0.9875. Decode step = 1000 x B / streamed chunks/s, at 100K context, real AL.

| B (rows) | off ms/step | mono ms/step | delta |
|---|---|---|---|
| 4 (20) | 22.19 | 18.81 | −3.38 ms (−15.2 %) |
| 8 (40) | 25.86 | 23.12 | −2.74 ms (−10.6 %) |
| 12 (60) | 28.63 | 27.27 | −1.36 ms (−4.8 %) |

- B = 4 and 8 are inside the §5 estimate (−2.5 to −4.5 ms). B = 12 is below it.
- 13-16 running (65-80 rows) still decline to production, now on the fused KDA path.
- Next steps:
  - P/D on the real layout (§7 step 2), with `DECODE_ATOM_SRC=src/atom-k31-tp8-decode-r2b`;
  - the `-mono-ix` indexer increment.
