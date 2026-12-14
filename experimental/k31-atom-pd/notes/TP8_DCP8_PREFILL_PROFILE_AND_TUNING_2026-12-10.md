# Kimi-K3.1 TP8/DCP8 (vLLM layout) on ATOM: prefill and decode profile, GEMM tuning (2026-12-10)

Context: run `runs/20261210T0146Z_k31-tp8dcp8-1p2d-c64-1h` gave 1,695 out tok/s against vLLM's 2,740 at C=64, with TTFT p50
13.7 s against 1.63 s. Its prefill ran at only 15-20K prompt tok/s, with 8K chunks taking about 0.4-0.56 s under `--enforce-eager`.
This note profiles that prefill (and, per the follow-up request, the decode) on one node, and tunes the GEMM shapes the run's logs
reported as untuned. It complements the log-only `notes/TP8_DCP8_GAP_ANALYSIS_2026-12-10.md` (reconciled in section 6).

Tags: [M] measured here, [R] read in code or logs, [I] inferred.

Stack: image profile `nightly1204` = `rocm/atom-dev:nightly_202612041506` (aiter b1bf2baa), with ATOM `src/atom-k31-ring-pd`
@2316b3a7a mounted read-only. Model `/shared_nfs/huggingface_models/Kimi-K3.1-Pro`. MI355X, node 117 (runner dB).
Node 198 (runner p1) did the first GEMM tuning pass and was preempted at 04:15:49 UTC; everything after that ran on 117.

## 0. Runs and files

| run dir (`runs/…`) | server | used for |
|---|---|---|
| `20261210T0355Z_k31-tp8dcp8-prefill-profile` | prefill0 of the run's plan, unchanged argv/env (eager, `multi` = Mooncake producer + `lmcache_offload` GTT tier, same LMCache/state env), plus `ATOM_TORCH_PROFILER_DIR` | **as-run** prefill profile, 136K-token prompt; AgentX-like load test |
| `20261210T0420Z_k31-tp8dcp8-solo-graphs-profile` | the coordinator's single server: prefill0 argv/env **without** a KV connector and **without** `--enforce-eager`, plus decode0's graph settings (`--cudagraph-capture-sizes [1..16] --cudagraph-mode FULL --level 3`), `--max-num-seqs 16`, `HSA_NO_SCRATCH_RECLAIM=1`; MNBT 8192 | P0 (136K, 512K), P1 (2K×4, 6K×2), decode B=4/8/16 at 100K context |
| `20261210T0425Z_k31-tp8dcp8-solo-norowshard` | as `solo-graphs`, plus `ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD=1000000` (turns the K3 row-sharded MoE tail off for prefill, see 2.3) | A/B of the prefill MoE collectives |
| `20261210T0435Z_k31-tp8dcp8-solo-mbt16k` | as `solo-graphs`, `--max-num-batched-tokens 16384` | P3 (16K chunks) |
| `20261210T0500Z_k31-tp8dcp8-solo-lmcache-p2` | as `solo-graphs` + `--kv-transfer-config {"kv_connector":"lmcache_offload","kv_role":"offload"}` (GTT tier env as the run) | P2 (P1 loads with the LMCache-only connector) |
| `20261210T0510Z_k31-tp8dcp8-solo-lmcache-noqr` | as `…-p2` without `AITER_QUICK_REDUCE_QUANTIZATION=INT4` | small-step all-reduce A/B |

Each dir has `plan.json`, `solo0|prefill0/{server.log,torch_prof/rank_*/}`, `bench/*.json` (client results) and `analysis/`
(per-step breakdowns). **Download:** `runs/20261210T0355Z_k31-tp8dcp8-prefill-profile/trace_rank0.json.gz` (as-run eager
prefill, 17 × 8K steps, done = 0…131K), `runs/20261210T0420Z_k31-tp8dcp8-solo-graphs-profile/trace_rank0.json.gz` (same
prompt on the graphs server) and `…/trace_decode_b16_rank0.json.gz` (56 decode steps at B=16, 100K context).

Tools (all stdlib, in `driver/ppbench/`):
- `prefill_profile_bench.py` — client phases `warm`, `profile`, `long`, `p1`, `load`, `decode`;
- `trace_breakdown.py` — per-step GPU span, busy, idle and ms per category. Steps are `ATOM::run_model` annotations, and kernels are tied to a step through their launch's correlation id;
- `breakdown_table.py`, `trace_seq.py` (one step's kernel sequence), `trace_comm_ctx.py` (the CPU ops that enclose each NCCL kernel), `trace_gap_ops.py` (host ops during GPU idle gaps), `trace_explore.py`.

## 1. Prefill: per-step breakdown (8K chunk, one request)

[M] Rank 0; rank 4 agrees within 1%. Short context = steps at done 0-16K; long = done 98-131K; "400K" = done ≈ 393-418K (P0 512K
prompt, steady steps only).

| category (ms per 8K step) | as-run eager, short | eager, ~115K | graphs, short | graphs, ~115K | graphs, ~400K | PP8×TP1 share (12-08, ~485K) |
|---|---|---|---|---|---|---|
| **Collectives: row-sharded MoE tail, NCCL RS/AG** (5 per MoE layer) | **139.5 (35%)** | **140.2 (33%)** | 138.7 | 137.7 | 138-141 (30%) | PP P2P 5.4% (overlapped) |
| MoE fp4 GEMM (stage 1 + stage 2) | 52.9 (13%) | 52.0 | 53.3 | 52.5 | 45 | 21.0% |
| Dense GEMM fp8 (FlyDSL 8w in_proj, o_proj, shared experts, q_b, wq_b) | 47.5 (12%) | 47.3 | 47.3 | 47.3 | 47 | 22.1% |
| Dense GEMM bf16 (**router gate + routed_expert_down on all 8192 rows, replicated on every rank**; routed up, f_b, fused_qkv_a) | 46.7 (12%) | 46.6 | 46.6 | 46.6 | 46 | 4.4% |
| MLA (sparse `mla_a8w8_qh16`, metadata, rope/cache, DCP kv index, `allgather_vec`) | 27.2 (7%) | 28.8 | 27.1 | 28.9 | 28 | 5.6% |
| AttnRes fused (next-layer mix on full rows) | 26.3 (7%) | 26.2 | 26.1 | 26.1 | 26 | 2.2% |
| Norm / quant / elementwise / misc | 16.1 | 16.7 | 16.2 | 16.8 | 18 | 1.6% |
| MoE routing / sort / fp4 quant / reduction | 15.5 | 15.5 | 15.9 | 15.9 | 16 | 0.9% |
| KDA (conv1d, k1/k2 chunk kernels, gated norm, state gather) | 13.1 (3%) | 13.0 | 12.9 | 12.9 | 13 | 5.4% |
| DSA indexer (logits, top-k, k cache) | 2.4 | **19.2 (4.5%)** | 2.4 | 18.9 | **62-70 (13-15%)** | 29.8% |
| DCP collectives (indexer `_all_gather_base`, NCCL) | 7.7 | 12.1 | 7.7 | 12.6 | 25 (5%) | – |
| **GPU span per step** | **397.7** | **421.8** | 396.2 | 418.6 | 469-477 | 251 (pp4) |
| GPU idle inside the step (host/launch gaps) | 2.5 (0.6%) | 4.0 (1.0%) | 2.0 | 2.3 | 2-4 | – |
| CPU time of `run_model` | 243 | 299 | 232 | 231 | 232 | – |
| kernels per step | 4,483 | 4,487 | 4,477 | 4,477 | 4,526 | – |

Findings:
1. **Host launch gaps are not the problem.** [M] The GPU is busy 99.0-99.5% of every 8K step, eager or not. The host
   enqueues a step in ~230-300 ms against ~400 ms of GPU work, so it stays ahead. Dropping `--enforce-eager` (graphs +
   `--level 3`) changes the prefill step by <0.5%, because prefill M>16 is never captured. **CUDA graphs / non-eager are
   worth ≤1% for prefill.** (Decode is a different story; see section 3.)
2. **The KV connector does not slow the step.** [M] As-run eager with Mooncake producer + `lmcache_offload` gives
   397.7 / 421.8 ms; no connector gives 396.2 / 418.6 ms. LMCache saves run off the critical stream.
3. **Collectives are the largest item: 33-35% of every prefill step.** [M/R] For steps of 4,096 tokens or more,
   `KimiDecoderLayer.post_attention_forward` takes the TP8 row-sharded tail (ATOM #3587, `takes_row_tail`,
   `_MOE_ROW_SHARD_MIN_TOKENS = 4096`). Per MoE layer it issues 5 serial NCCL collectives on the compute stream (`trace_seq`, step 1):
   - reduce-scatter of the o_proj partial, ~330 µs;
   - all-gather of the normed MoE input, ~307 µs;
   - reduce-scatter of the routed latent (3584 wide), ~214 µs;
   - reduce-scatter of the shared-expert output, ~326 µs;
   - all-gather of the residual output, ~306 µs.

   That is about 1.49 ms per layer, × 92 = 138 ms per step. Nothing overlaps them.
   - The tensors are 8192 × 7168 bf16 = 117 MB per collective. At ~307 µs that is roughly 330 GB/s bus bandwidth, so NCCL is
     already near link speed. The fix has to move fewer bytes or hide them (section 4).
   - The run sets `AITER_QUICK_REDUCE_QUANTIZATION=INT4`, but quick-reduce never sees these tensors: it only serves all-reduce.
     It ran 3 times per step (layer 0 and the dense paths).
4. **Context adds the DSA indexer and nothing else.** [M] The indexer and its DCP gather go from 10 ms (short) to 31 ms
   (115K) to ~90 ms (400K) per step. Everything else is flat. Step time is 0.40 s → 0.42 s → 0.47 s, which matches the run's
   0.400 / 0.436-0.488 s per context bucket (gap analysis 2.2).
5. **First-use JIT stalls.** [M] The first step that crosses a new context bucket stalls on the host inside
   `aiter::sparse_attn_indexer`: 0.47 s at 24K context and 3.0 s at 401K (`aiter_routed::top_k_per_row_decode` building a
   kernel for the new size). The other ranks then wait in the next DCP all-gather (+0.46 s on rank 0). This is paid once per
   server per bucket, so it costs ~1% over an hour, but it shows up as TTFT spikes on the first long requests. Pre-warm with
   one ≥600K prompt in the prefill gate.
6. **Compared with PP8×TP1** (12-08 profile, same model): PP8 spends ~1.8-2.0 GPU-s per 8K tokens; TP8/DCP8 spends 8 × 0.40-0.47 =
   3.2-3.8 GPU-s. About 60% of the difference is the collectives (1.1 GPU-s), and ~30% is work every TP rank repeats on all rows
   (router gate + latent down-projection 0.29 GPU-s, AttnRes 0.17, routing/sort 0.11). Per-token MoE fp4 and fp8 dense GEMM cost is
   the same in both layouts. The DSA indexer is cheaper per token under DCP (it splits the KV): 13% at 400K versus 30% at 485K on PP8.

### 1.1 P1: steps with finishing requests (standalone, no connector)

[M] 200 prompts of 2,048 tokens at 4 in flight, and 100 of 6,144 at 2 in flight:
- each prefill step holds 2 requests (4,096 or 12,288 tokens);
- every 2 finished requests add one ~20 ms CUDA-graph step (sample + DSpark first draft);
- a 4,096-token step takes 225 ms, 99.5% busy. That is 18K tok/s, against 20.4K for 8K steps, so there is ~25 ms of fixed
  cost per step;
- the two cases give 13.9K and 16.0K prompt tok/s.

**The run's +0.24 s per finishing step (gap analysis 2.2) does not reproduce in compute.** Without a KV connector, a finishing
request costs ~10 ms. The excess must therefore come from the P/D producer path, for example:
- the Mooncake producer hand-off,
- the LMCache save fence,
- the state save.

Our standalone servers never exercised it: a request without `kv_transfer_params` does no transfer. That needs a profile with a decode
consumer attached, or a py-spy dump on the run's prefill. P2 (LMCache-only connector) is in 1.4.

### 1.2 Throughput under AgentX-like load (prefix reuse, 60-200K prompts, 4 sessions in flight)

[M] `prefill_profile_bench.py load`: each session starts at 60-120K tokens and grows by 4-16K per turn up to ~200K, with a mean
prompt of 146-147K. HBM prefix hit was 87-88% in all cases.

| server | computed (new) tok/s | engine "avg prompt throughput" late samples |
|---|---|---|
| as-run (eager, connector + GTT tier, row-shard, 8K) | 16.4K (424 s) | 14.0-16.0K |
| graphs, no connector, **row-shard off**, 8K | **18.9K** (242 s) | 12.7-19.5K |
| graphs, no connector, row-shard on, **16K chunks** | 16.9K (251 s) | 19.7K |

These loads are short and noisy (one window each), so use them only for direction. The clean comparisons are the per-step traces.

### 1.3 Two cheap prefill A/Bs

[M] Rank-0 traces, same 136K prompt:

| | ms per 8K step, short / ~115K context | Δ |
|---|---|---|
| baseline (graphs server, row-shard on, 8K) | 396.2 / 418.6 | – |
| **row-shard off** (`ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD=1000000`) | **373.2 / 395.7** | **−5.8% / −5.5%** |
| 16K chunks (`--max-num-batched-tokens 16384`) | 802-848 per 16K = 401-424 per 8K | ±0 |

**Row-shard off** routes the attention and MoE outputs through `tensor_model_parallel_all_reduce`.
- Gain: collectives 139 → 79 ms per step, because quick-reduce INT4 (`allreduce_prototype_twoshot<CodecQ4>`) serves 117 MB in
  ~0.43 ms, and there are only 2 collectives per layer instead of 5.
- Cost: bf16 GEMM +23 ms and AttnRes +15 ms, because the routed up-projection and the attn-res mix now run on all rows instead
  of 1/8.
- The same env also enables dual-stream shared experts above 1,024 tokens.
- At 4,096-token steps (P1 2K) it was slower: 12.9K against 13.9K tok/s.
- **Caveat:** INT4 quick-reduce on prefill activations changes numerics. Run a GSM8K gate (real AL) before using it.

**16K chunks** do not help long single-request prefill. The step is GPU-bound and its fixed per-step cost is ~2% (section 1).
Larger chunks only help batches of many short requests. Under TP8, layer 0's dense N per rank is 8448, so the M > 15,887
FlyDSL/CK overflow (G9 P7) cannot trigger. Correctness was not re-checked, because the servers run synthetic AL.

### 1.4 P2 (LMCache-only connector) and small steps: all-reduce latency bound

[M] With `lmcache_offload` on, the same P1 loads ran as follows.
- **2K × 4: 12.8K tok/s** (no connector: 13.9K), p50 latency 0.53 s (0.46).
- **6K × 2: 17.1K** (16.0K).
- LMCache saves cost ~5 ms each and stay off the critical path.
- The scheduler now forms steps of 3 + 1 requests (6,144 / 2,048 tokens) instead of 2 + 2.

**Small steps are disproportionately expensive** [M, `…-lmcache-p2/analysis/p1_2k_rank0`]:

| step | GPU ms | TP all-reduce ms | share |
|---|---|---|---|
| 2,048 tokens (1 request) | 221 | **118** | 53% |
| 6,144 tokens (3 requests, row-sharded) | 300 | 110 | 37% |
| 8,192 tokens (single long request, §1) | 400 | 139 | 35% |

- Below 4,096 tokens the post-attention path is the plain `tensor_model_parallel_all_reduce`, 2 per layer.
- At 2,048 × 7168 bf16 (29 MB), every all-reduce costs **~0.4 ms**, about the same as quick-reduce INT4 at 117 MB:
  - with quick-reduce INT4: `allreduce_prototype_twoshot<CodecQ4>`, 1,974 calls, 417 µs each;
  - without it (`…-noqr`): `cross_device_reduce_2stage`, 0.4 ms each, same step time 226 ms.
- So a 2K-token step costs 55% of an 8K step, and short or finishing chunks run at ~9K tok/s.
- **Removing INT4 does not help.** Both custom all-reduce kernels are latency-bound at this size.
- Untested candidates:
  - NCCL or a fused GEMM + AR epilogue for 8-64 MB;
  - lower `_MOE_ROW_SHARD_MIN_TOKENS` so 2K steps take RS/AG;
  - fold the two per-layer ARs into one.
- This is a plausible compute-side part of the run's "finishing steps take 0.67 s" (many of them are short tails); the P/D hand-off
  is still unprofiled.
- Caveat: the noqr window included first-use JIT (its warm-up request raced the server start), so its throughput (11.7K) is
  not comparable. Only its per-step breakdown is.

## 2. GEMM tuning (task A): untuned shapes of the run

### 2.1 Shapes [R]

Counts are from `prefill0/server.log` (aiter logs each miss once per rank per (shape, M), so counts ≈ 8 × distinct M) and
`decode{0,1}/server.log`.

| shape | dtype | layer | where | M seen | lines |
|---|---|---|---|---|---|
| N=256, K=7168 | bf16 | **DSpark drafter `write_context_kv`**: the k+v rows of the GQA `qkv_proj` (2 × 16 kv heads × 64 / TP8 = 256), applied to the target's aux hidden for context rows (`kimi_k3_dspark_gqa.py:254`) | prefill | 1,872 distinct, 2,053-14,927 (p25/p50/p75 5,846 / 9,274 / 11,438); chunk + window context rows, so it goes above 8192 | 15,416 |
| N=4096, K=1536 | fp8 a8w8 bpreshuffle | **DSA indexer `wq_b`** (32 heads × 128, replicated) | prefill | 926 distinct, 19-8,192 (p50 3,040; 370 in 4097..8192) | 13,208 |
| N=4096, K=1536 | fp8 | indexer `wq_b` | decode | 5, 10, …, 80 (5 × bs for bs 1..16, the graph ladder) + 256 (warm-up) | 8 per M |
| N=18432, K=1536 | fp8 | **MLA `q_b_proj` under DCP query replication** (`qrep_tp_override`: all 96 heads on every rank in decode; prefill is TP-split and tuned in the image) | decode | 5..80 | 8 per M |

**Padding** [M, `get_padded_m` in the image, aiter b1bf2baa]: the lookup is exact M, then gl0 (multiple of 64/128), then gl1
(next power of 2).
- For N=4096/K=1536 and N=256/K=7168, gl1 goes up to **16384** (8193 → 16384).
- For N=18432/K=1536, gl1 caps at 8192.
- So a row keyed B serves every M in (B/2, B] that has no exact or gl0 row.
- Prefill buckets: 4096x1536 at B = 256..8192, and 256x7168 at B = 4096, 8192, 16384, each tuned at the p25/p75 of the
  bucket's real M.
- Decode uses the exact ladder M.

### 2.2 Method

Same as G9 v2 and D2/D3; scripts are in `src/gemm-k31-tp8dcp8-{prefill,decode}/work/`.
- **Tuners** (nightly image, its own tables, no mounts):
  - fp8: `gemm_a8w8_bpreshuffle_tune.py --libtype flydsl -k`;
  - bf16: `gemm_tuner.py` via `prune_bf16.py`, so all libtypes plus `--with-hipblaslt`, with the FlyDSL catalog pruned to the
    1,221 hgemm names in the image's gfx950 bf16 tables plus the G9 list.
- **Selection** (`select_bucket.py`): per bucket, the candidate with the minimum worst-case regret over its two tuning M. bf16
  keeps only err_ratio 0 rows, because the split-K FlyDSL bf16 winners had err 0.013. Decode keeps the tuner winner at each M
  (`sel_new.py`). Keys already in the image's merged tables are skipped.
- **Validation** (`val_fp8.py`, `val_bf16.py`): base then tuned, paired on the same GPU.
  - Op: the production op (`aiter.gemm_a8w8_bpreshuffle` / `tgemm.mm`).
  - Timing: CUDA-graph replay with rotated weights.
  - Checks: allclose(2e-2) against the default output, plus the fp32-reference error rate.
- **Pruning** (`prune.py`):
  - prefill bucket: geomean ≥1.05x, every M ≥0.95x, all allclose, no added error;
  - decode exact: ≥1.05x, allclose, no added error.

### 2.3 Results

[M] Paired base → tuned on node 117 (GPUs 0-3), µs per call; full per-M lists in `speedup_*.txt`. Every tuned point is
allclose to the default kernel's output; the fp32-reference error rate is 0 for both (`work/val_tuned_*.txt`).

**Prefill fp8, `src/gemm-k31-tp8dcp8-prefill/a8w8_bpreshuffle_tuned_gemm_kimik31tp8prefill.csv`** (4 FlyDSL rows, md5 283da0c6…):

| key M (serves) | kernel | real M validated: speedup | geomean / min |
|---|---|---|---|
| 256 (129-256) | `flydsl_bpreshuflle_16x64x256` | 153-256: 1.16-1.49 | 1.23 / 1.16 |
| 512 (257-512) | `flydsl_bpreshuflle_64x64x256` | 332-512: 1.43-1.74 | 1.65 / 1.43 |
| 4096 (2049-4096) | `flydsl_bpreshuffle_8w_256x256x128_1x0` | 2162-4096: 0.99-1.34 (M=3320 33.6 → 25.1 µs) | 1.24 / 0.99 |
| 8192 (4097-8192) | `flydsl_bpreshuffle_8w_256x256x128_2x8` | 4796-8192: 1.12-1.44 (M=8192 69.1 → 54.7 µs; M=8100 75.0 → 53.6) | 1.32 / 1.12 |

- Dropped: b1024 (geomean 1.01, min 0.93) and b2048 (1.04 / 0.85). Those buckets stay on the default kernel.
- 4096x1536 at M < 129 is not tuned (13 distinct M).

**Prefill bf16, `kimik31tp8prefill_bf16_tuned_gemm.csv`** (1 row, md5 63762d8c…): 256x7168 at key 4096 (hipBLASLt
`MT128x160x64`, solidx 440194, image-specific).
- 2053-4096: 0.96-1.51x, geomean 1.16 (M=4096 39.6 → 26.1 µs).
- b8192 (1.02 / 0.93) and b16384 (1.06 / 0.93) were dropped. The default is already within ±10% there.

**Decode fp8, `src/gemm-k31-tp8dcp8-decode/a8w8_bpreshuffle_tuned_gemm_kimik31tp8decode.csv`** (31 FlyDSL rows, md5 7abda0a1…;
exact ladder M):

| M | 5 | 10 | 20 | 40 | 60 | 80 |
|---|---|---|---|---|---|---|
| 4096x1536 (indexer wq_b) | 3.94 → 3.08 (1.28) | 1.29 | 4.20 → 3.62 (1.16) | 4.19 → 3.80 (1.10) | 4.27 → 3.90 (1.09) | 6.25 → 4.63 (1.35) |
| 18432x1536 (MLA q_b, DCP replicated) | 6.66 → 5.75 (1.16) | dropped (1.05) | 7.79 → 6.55 (1.19) | 8.94 → 7.20 (1.24) | 10.60 → 8.45 (1.25) | 16.21 → 8.67 (**1.87**) |

All 16 M values of 4096x1536 were kept (1.07-1.35x). 15 of 16 for 18432x1536 were kept (1.11-1.89x; M 65-80 are 1.77-1.89x).

**What it buys** [I]: 24 layers × Δ per call.
- Prefill: ~0.35 ms per 8K step (0.1%).
- Decode: 0.04 ms per step at B=4 and 0.22 ms at B=16 (0.6%).

As the gap analysis predicted, these tables are hygiene, not a lever.

Notes:
- FlyDSL rows JIT-compile at first use in each rank. Under decode graphs that happens at capture. Pre-warm the prefill.
- The image has no FlyDSL AOT entries for these kernels ("not built here: AITER_FLYDSL_AOT_RUNTIME_BUILD=0" during tuning).
  The production op in the validation containers still ran them: the speedups and kernel names in `val_tuned_*` confirm it.
- Re-check in the first server with `AITER_LOG_TUNED_CONFIG=1`.
- No key overlaps the image's tables (checked against the merged table) or the other file. Prefill and decode files are separate
  so that each role mounts only its own.
- Untuned lists (`a8w8_bpreshuffle_untuned_gemm_kimik31tp8{prefill,decode}.csv`, `kimik31tp8prefill_bf16_untuned_gemm.csv`)
  follow aiter's model_configs convention for an upstream table PR. The same re-check list as G9 applies: kernelId/name on main,
  getPaddedM, re-time.
- Node 198 ran the prefill tunes: fp8 770 s, bf16 305 s. It was preempted during the decode tune, which was rerun on 117 in 661 s.
  `work/tune_d_fp8_198_preempted.log` is the partial log.

## 3. Decode (TP8/DCP8, CUDA graphs FULL 1..16, DSpark 4 drafts, synthetic AL 3.363, 100K-token contexts)

**Mono decode was not active in this standalone server.** [M log `solo0/server.log`] With no connector the connector guard
passes, but mono is refused on every rank: "Kimi-K3 mono decode off: layer 1 in_proj is torch.float8_e4m3fn: the kernels read
bf16". The cause is that the online ptpc_fp8 quant makes the KDA in_proj fp8. The log also says "mono indexer off: wq_b fp8
per-token". Only the "mono decode wrapper" (LM head) is installed. Mono also caps at 64 rows, and B=16 is 80 rows. These numbers are
therefore the **production (non-mono) decode, standalone**. Lifting the refusal is the subject of the other agent's backport
(main #2980 "read FP8 dense projections in place" + the connector guard).

### 3.1 Step time

| B (rows = 5B) | standalone, client stream (no profiler) | standalone, trace period / GPU span in `run_model` | run P/D decode (gap analysis, derived) | vLLM |
|---|---|---|---|---|
| 4 | **22.8 ms** | 24.0 / 22.4 | 25.5 | 19.5 |
| 8 | **27.0** | 27.9 / 26.3 | 32.2 | 23.0 |
| 16 | **34.9** | 36.1 / 34.2 | 42.5 | 32.9 |

Standalone is 2.7-7.6 ms per step faster than the run's derived P/D numbers at the same batch. This is **not** a mono effect,
because mono was off in both. Candidate causes:
- the Mooncake consumer;
- mixed and longer contexts in the run;
- MNBT 256 against 8192;
- the run's numbers being derived from client tok/s.

Against vLLM, standalone ATOM is +3.3 / +4.0 / +2.0 ms per step at B = 4 / 8 / 16.

### 3.2 Breakdown per step (rank 0, ms; `analysis/dec_b{4,8,16}_rank0.json`)

| category | B=4 | B=8 | B=16 | what |
|---|---|---|---|---|
| MoE fp4 (stage 1 + stage 2) | 4.97 | 6.79 | 9.16 | `gemm1_a4w4 …bm16` / `mfma_moe1 …t32x64` + `gemm2_a4w4`; ≈ expert-weight streaming |
| Dense fp8 (`kernel_gemm_0` FlyDSL, CK preshuffle) | 3.71 | 4.60 | 5.83 | KDA in_proj / o_proj, shared experts, MLA q_b (18432x1536 untuned), indexer wq_b |
| **Dense bf16** | 3.20 | 3.69 | **5.65** | **router gate 7168→896 (8.9 µs) + routed_expert_down 7168→3584 (27-31 µs) + routed_expert_up (16 µs) per layer, all `ReplicatedLinear` bf16, so every rank reads the full 115 MB/layer at 1.4-3 TB/s**; DSpark write_context_kv |
| TP all-reduce (lamport two-shot, `cross_device_reduce_2stage`) | 2.86 | 3.21 | 3.43 | 2-3 per layer; on the shared-expert stream at B=16 |
| norms / quant / misc | 2.65 | 2.57 | 2.28 | |
| AttnRes fused | 1.73 | 1.73 | 1.76 | 186 per step |
| KDA (ReplaySSM, conv update, gated norm) | 1.60 | 1.63 | 1.75 | |
| MoE routing / sort / quant | 1.57 | 1.67 | 3.10 | |
| MLA (sparse decode + metadata 26 µs/layer + DCP LSE combine 20 µs/layer) | 1.36 | 1.64 | 2.18 | `kn_get_mla_metadata_v1_2_parallel` is rebuilt for each of the 24 indexer layers |
| DSA indexer | 0.84 | 1.00 | 1.18 | paged logits + radix top-k |
| DCP all-gather (`allgather_lastdim<float>`) | 0.24 | 0.32 | 0.48 | |
| idle inside the graph replay | 1.45 | 1.44 | 1.45 | |
| outside `run_model` (drafter propose, sampling, postprocess) | ~1.6 | ~1.6 | ~1.9 | period − span |

### 3.3 Where the ~2-4 ms per step against vLLM goes [I]

These are the levers, sized at B=16.
1. **Replicated bf16 latent-MoE projections: 5.65 ms.**
   - Router, latent down and latent up are bf16 and replicated on all 8 ranks, and they run at only 1.4-3 TB/s.
   - Options: shard them across TP (down column-parallel + all-gather of the latent, which is 80 × 3584 bf16, tiny), or make them
     fp8 (they are in the `exclude_layer` list, so accuracy must be checked).
   - Either is worth about −3 to −4 ms per step.
   - vLLM runs `kdamoe` with a "latent tail kernel" [R gap analysis].
2. **Mono / fused chain: norm/quant/misc 2.3 + AttnRes 1.8 + routing 3.1 + in-graph gaps 1.45 ms.** These are what mono fuses.
   It is blocked here by the fp8 in_proj (fixed on main by #2980) and the 64-row cap.
3. **AR fusion.** Today `lamportAllReduce` → `add_rmsnorm_quant` → `_attn_res_fused` run back to back. vLLM fuses AR + AttnRes.
   Worth about 1 ms.
4. **DCP MLA metadata per indexer layer, 0.6 ms.** Upstream main #3622 "Reuse native sparse DCP decode plans across layers" is
   not in our tree. Also #3628 (fuse ReplaySSM decode with conv and gate projection), worth about 0.5 ms.
5. **Untuned 18432x1536 / 4096x1536 at M 5-80: ≤0.3 ms** (section 2.3).

## 4. Ranked prefill fixes (expected prefill-rate gain, effort)

| # | item | evidence | expected | effort |
|---|---|---|---|---|
| 1 | **Hide or shrink the row-sharded MoE collectives** (5 serial NCCL RS/AG per MoE layer, 35% of the step). (a) Run the shared-expert branch and its reduce-scatter on the alt stream, overlapped with router → down → fp4 MoE (0.47 ms of 1.14 ms per layer hides). (b) Fold the routed and shared reduce-scatters into one by applying routed norm + up_proj before the scatter only where cheaper, or keep the shared experts local (replicated weights, +~12 GB per rank) so their RS disappears. (c) Look at main's SP-prefill / TP MegaMoE work (#3511, #3512) for the K3 tail. | §1 finding 3, `trace_seq` | (a) −8 to −10% per step; (a)+(b) −15 to −20% | (a) 1-2 d; (b) 3-5 d |
| 2 | **Stop computing the router gate and latent down-projection on all 8192 rows on every rank** (`ReplicatedLinear` bf16, 106 + 286 µs per layer = 36 ms per step). Compute them on the local 1/8 rows and all-gather the 4,480-wide latent + logits instead of the 7,168-wide hidden (pairs with 1b), or make them fp8. | §1 table (bf16 12%) | −6 to −8% | 2-3 d, plus an accuracy gate if fp8 |
| 3 | **Config A/B now: row-shard off** (`ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD=1000000`): all-reduce via quick-reduce INT4, plus dual-stream shared experts | §1.3 | −5.8% per 8K step (+7% slower on 4K steps), load 18.9K vs 16.4-16.9K | config only; **needs a real-AL GSM8K gate** (INT4 AR on prefill) |
| 4 | **AttnRes on full rows** (`_attn_res_fused` 26 ms per step, 142 µs per layer): move the all-gather after the next layer's attn-res mix, or row-shard the mix, so it runs on 1/8 of the rows as the tail's own mix already does (18 µs) | §1 table | −4 to −5% | 1-2 d |
| 4b | **Small-step all-reduce latency** (§1.4: 0.4 ms per 29 MB AR, 53% of a 2K-token step; short/finishing chunks run at ~9K tok/s) — route 8-64 MB ARs to a faster path (NCCL / fused epilogue), or row-shard from 2K tokens | §1.4 | short-step cost −30-40%; run-level a few % (share of short steps) | 1-2 d to A/B paths |
| 5 | **DSA indexer at long context under DCP** (13-15% at 400K, plus 5% DCP gather): port the dense HIP logits + sampled top-k from our PP8 branch to the DCP path; pre-warm ≥600K to avoid the 0.5-3 s first-use JIT stalls | §1 findings 4-5 | −3% at 128K, −10% at 400K; TTFT spikes gone | 2-4 d; warm-up: hours |

Not worth it for prefill: CUDA graphs / non-eager (≤1%), 16K chunks (±0 on long prompts), and the tuned GEMM tables (≤0.5%,
section 2.3). The finishing-request overhead belongs to the P/D connector path (1.1) and needs its own profile with a decode
attached.

## 5. How to use the new tables in the next TP8/DCP8 run

Tables (node 117 validated; image `nightly1204` only):
- `src/gemm-k31-tp8dcp8-prefill/` — `mounts.env` defines `NIGHTLY_GEMM_MOUNTS` (fp8 + bf16 CSV, mount on the prefill);
- `src/gemm-k31-tp8dcp8-decode/` — `mounts.env` defines `NIGHTLY_GEMM_MOUNTS` (fp8 CSV, mount on decodes).

Driver hook (separate commit; default off, existing runs unchanged):
- `driver/serve.sh`, nightly1204 branch, reads two optional run-dir files:
  - `NIGHTLY_GEMM`: lines `<prefill|decode|all> <dir>`; each dir's `mounts.env` is sourced and its `NIGHTLY_GEMM_MOUNTS` is added
    on nodes of that role;
  - `NIGHTLY_EXTRA_MOUNTS`: raw docker `-v` arguments, one per line, added on every node.
- `driver/launch.sh` writes them from the env `NIGHTLY_GEMM` / `NIGHTLY_EXTRA_MOUNTS` (comma-separated entries).
- `driver/launch_tp8dcp8.sh` sets `NIGHTLY_GEMM` when `TP8_GEMM=1`.

Next TP8/DCP8 run:
```
cd /shared_nfs/rbrugaro/infx_k31_atom
TP8_GEMM=1 PREFILL="<runner>:<ip>" DECODE="<rA>:<ipA> <rB>:<ipB>" [OVERRIDE=…] setsid nohup bash driver/launch_tp8dcp8.sh > /tmp/tp8.log 2>&1 &
# equivalent explicit form:
NIGHTLY_GEMM="prefill $PWD/src/gemm-k31-tp8dcp8-prefill,decode $PWD/src/gemm-k31-tp8dcp8-decode" … driver/launch_tp8dcp8.sh
```
Check:
- `docker inspect infx-prefill0 | grep kimik31tp8` shows the mounts;
- the prefill log no longer reports `M:4097-8192, N:4096, K:1536` as untuned;
- the decode logs no longer report `N:{4096,18432}, K:1536` at M 5-80 (except M=10 for 18432, which was dropped).

Expect no measurable throughput change from the tables alone (section 2.3).

Profile-driven settings for the next run, in order of value (section 4):
1. Optional, gate first: `ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD=1000000` on the prefill (row-shard off, −5.8% per 8K step).
   Needs a real-AL GSM8K gate because the all-reduce becomes INT4 quick-reduce.
2. Pre-warm the prefill with one ≥600K prompt, so the first-use JIT stalls are not inside the measured hour.
3. Keep 8K chunks: 16K gives nothing for long prompts here. It may still help the many ≤4K turns (gap analysis 2.2); test that
   only under the AgentX load.

## 6. Reconciliation with `TP8_DCP8_GAP_ANALYSIS_2026-12-10.md`

The two analyses agree on the main numbers.
- Step time vs context: 0.40 → 0.47 s per 8K step from short to 400K context, measured here, against 0.400 → 0.488 s from the
  logs.
- Untuned GEMMs: ≤1%, now measured at 0.1% (prefill) and 0.6% (decode at B=16).
- The context-dependent term: the DSA indexer, 5% at 128K and 15% at 400K, which matches the logs' ~7% hour average.

Differences and additions:
1. **New top prefill item: collectives, 35% of every 8K step.** The gap analysis's stack table assumed the TP8 all-reduce
   runs through quick-reduce INT4. In practice, steps of 4,096 tokens or more take the row-sharded MoE tail: 3 NCCL
   reduce-scatters + 2 all-gathers per layer, serial, never quick-reduce. Its "prefill capacity" row (cause 3) should list this
   first, ahead of 16K chunks. Item 1 of section 4 and the row-shard-off A/B (−5.8%) are the measured levers. vLLM avoids this
   pattern with MegaMoE EP8 (routed tail on own rows) + ShardQ SP prefill (gap analysis 2.5). An EP8 prefill (P4 of the
   gap analysis's plan) was not tested here and is the natural next experiment.
2. **16K chunks: no gain for long prompts** (P3, ±0 per token). The step's fixed cost is ~2%, not the 0.31 s intercept of the
   log fit. That intercept and the "+77 ms per extra request" belong to the P/D run's environment, not to compute.
3. **Finishing-step overhead (+0.24 s, 18% of the hour): not reproduced without the P/D producer.**
   - Standalone P1 costs ~10 ms per finishing request (one 20 ms graph step per 2 requests).
   - The as-run connector config (Mooncake producer + LMCache GTT) gives the same 8K step as no connector.
   - The excess therefore sits in the producer hand-off to a decode (transfer, fence, state save) or in the scheduler while
     transfers are pending.
   - P2 (LMCache-only connector, 1.4) shows no save cost on the critical path, but short steps of 2K tokens are all-reduce-latency bound (53% of a 221 ms step), which accounts for part of the slow short tails.
4. **Decode.**
   - Standalone TP8/DCP8 decode with mono **off** (the fp8 in_proj refusal; see section 3) is already 2.7-7.6 ms per step faster
     than the run's derived P/D step at equal batch. That part of the +6-10 ms is not mono. It comes from the P/D environment
     (connector, contexts, MNBT 256, the derivation itself).
   - The remaining standalone gap to vLLM is +2-4 ms per step. The largest named item is the replicated bf16 latent-MoE
     projections (5.65 ms at B=16), then the unfused norm/AttnRes/routing chain that mono or vLLM's kdamoe fuse.
5. **CUDA graphs for prefill are worth ≤1%.** The GPU is 99% busy in eager.
