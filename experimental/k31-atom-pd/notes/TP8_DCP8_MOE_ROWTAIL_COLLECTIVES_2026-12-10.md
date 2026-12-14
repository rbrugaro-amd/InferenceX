# Kimi-K3.1 TP8/DCP8 prefill: the MoE row-tail collectives on aiter's intranode RS/AG (plan item #3, 2026-12-10)

Desk work only: no GPU, no runner, no upstream post. Plan: `notes/TP8_DCP8_KERNEL_WORK_PLAN_2026-12-10.md` item #3 (and
#12, the shared-expert overlap). Profile: `notes/TP8_DCP8_PREFILL_PROFILE_AND_TUNING_2026-12-10.md` §1 finding 3 and §4 #1.
Tags: [M] measured (source given), [R] read in code or PR text, [I] inferred.

## TL;DR

- **Branch `infx/k31-tp8dcp8-rowtail-comm`** on the rbrugaro-amd/ATOM fork, on top of the final prefill r2 head `925494ccf`.
  It adds two commits, both default off:
  - `5267babdd`: `ATOM_K3_ROW_TAIL_COMM=nccl|ca|qr|fly` routes the row tail's 3 reduce-scatters and 2 all-gathers per MoE
    layer to aiter instead of NCCL.
  - `8351c3823`: `ATOM_K3_ROW_TAIL_SHARED_OVERLAP=1` moves the shared experts and their reduce-scatter to the MoE alt stream.
- **Serving tree:** `src/atom-k31-tp8-rowtail-comm`, a detached worktree at `8351c3823`.
- **Tests:** CPU tests pass on the CPU venv: 332 passed, 8 skipped (the new tests, the Kimi row-tail tests, `tests/test_envs.py`,
  Qwen SP and `tests/distributed`). The GPU test and the benchmark are written but have not run.
- **Correction to the plan: the 1.8-2.3× speed-ups are for quantized collectives, not exact bf16.** [R]
  - aiter#8968 `qr_reduce_scatter` uses the QuickReduce **INT4** codec (max error 0.17, limit 0.3, against an fp32 sum).
  - aiter#9522's exact level (`FP`) is at RCCL speed at TP8: an RS+AG pair at 16K tokens takes 775.8 µs against 789.9.
  - Only its INT8/INT4 levels are 2-3× faster.
- **Expected gain [I]:**

  | option | per 8K step | prefill rate |
  |---|---|---|
  | exact (`fly:fp` or `ca`), collectives only | 0 to −5% | — |
  | + shared overlap | −8 to −15% | — |
  | quantized RS (`fly:int8` or `qr`) + overlap | **−13 to −17%** | **+15-20%** |
  | + INT4 MoE-input gather (riskier) | up to −20% | — |

  For comparison, the existing "row-shard off" A/B gives −5.8%. Everything quantized must pass the GSM8K gate.
- **Validation:** one node.
  - `bench_node.sh`: the GPU test plus a benchmark at the real shapes, NCCL against every backend, with numerics; about 45 min.
  - `ab_arms.sh`: server A/B arms on the same tree and overlay, run through the r2 agent's D5 harness.

  Commands are in §6.

## 1. What runs today [R]

`KimiDecoderLayer.post_attention_forward` takes the row tail for TP8 steps of at least 4096 tokens (`takes_row_tail`:
`_MOE_ROW_SHARD_MIN_TOKENS = 4096`). It never runs under graph capture or TBO. Per MoE layer it issues 5 collectives through
`TpRowShard` (`atom/distributed/tp_rows.py`), all on the compute stream. The tree is `2316b3a7a`; main `9a59c3c08` has the same
`tp_rows.py`.

| # | call | tensor at 8K | profile µs [M] |
|---|---|---|---|
| 1 | `rows.scatter(attn_partial)` | RS [8192, 7168] bf16, 117 MB | 330 |
| 2 | `rows.gather(hidden_rows)` | AG [1024, 7168] → [8192, 7168] | 307 |
| 3 | `rows.scatter(routed_output)` | RS [8192, 3584], 59 MB | 214 |
| 4 | `rows.scatter(shared_experts(h))` | RS [8192, 7168] | 326 |
| 5 | `rows.gather(output)` (residual) | AG [1024, 7168] | 306 |

The total is 1.48 ms per layer × 92 layers = 137-139 ms of a 396-421 ms step, at about 330 GB/s bus bandwidth.
- `TpRowShard` calls `group.reduce_scatter_tensor(..., use_custom=False)` and `group.all_gather(..., use_custom=False)`.
  That is the PyNccl path.
- `AITER_QUICK_REDUCE_QUANTIZATION=INT4` never reaches these calls.

How aiter's communicators are wired into ATOM today (image aiter b1bf2baa) [R]:
- `GroupCoordinator.device_communicator` (`CudaCommunicator`) owns three communicators:
  - `pynccl_comm`;
  - `ca_comm` (`CustomAllreduce`: IPC pool of 1 GiB, with all-reduce, reduce-scatter and all-gather kernels for 2/4/8 ranks);
  - `qr_comm` (`QuickAllReduce`, built only when `AITER_QUICK_REDUCE_QUANTIZATION` is set).
- `reduce_scatter_tensor(use_custom=True)` dispatches to `ca_comm.custom_reduce_scatter` when `should_custom_rs` accepts the
  tensor. The gfx950 first-dim cap is 256 MiB.
- `all_gather(use_custom=True, dim=0)` dispatches to `custom_all_gather`. The per-rank cap is pool/(2·W) = 64 MiB.
- So the exact `ca` path needs no overlay. aiter's own comment: on MI355X TP8 the copy-in path is "level with RCCL from
  192 MiB up; a registered input is ahead".
- Qwen4Exp SP (`models/qwen4_exp.py` `_SequenceParallel`) already uses this pattern behind `ATOM_USE_CUSTOM_ALL_GATHER`.
- The image also ships `aiter.ops.quick_reduce_scatter.qr_reduce_scatter`, but at 4 ranks only.

## 2. Upstream re-check (12-10 ~05:20 UTC) [R]

**ROCm/ATOM.** `git fetch origin main` gives `9a59c3c08`, unchanged; `tp_rows.py` is identical to our tree.
PR list queries: reduce-scatter, row tail, open all-gather.
- **Nothing wires RS/AG for the K3 row tail.**
- #3637 (open) folds the routed and shared all-reduces, but only in the 1024-4096 window. At ≥4096 tokens, per its own text,
  "`row_sharded_moe` is main's code again".
- #4338 (draft): MXFP8 reduce-scatter for the MiniMax-M3 SP MegaMoE (GSM8K 0.9641 → 0.9628).
- #4261: Muse Spark row-sharded TP+EP.
- #3632 (merged): Qwen SP collectives over SDMA, gfx942.
- **There is nothing to port: the wiring is new.**

**ROCm/aiter.** Open PRs matching reduce-scatter / all-gather:

| PR | state | what it is |
|---|---|---|
| #8968 | open | QR RS for 8 ranks on gfx950, ragged input. Head `ae4c2093`, base `057d8184` |
| #9522 | draft, open | Lamport RS/AG. Head `c1cb4b56`. Its base is the branch of **#8509 (open)**, "Lamport quick-allreduce", not main |
| #8973 | open | QR RS route fold, for the a8w4 OPUS MoE stage 2. Not our CK a4w4 path |
| #9512 | open | MegaMoeTP big-M, int4 y gather. M3-shaped |

The local `aiter/` fetch still fails ("pack has 14 unresolved deltas"), so the diffs come from `patch-diff.githubusercontent.com`.
- On copies of the image's b1bf2baa files: #8968 applies clean, and #8509 + #9522 apply clean stacked.
- The r2 agent built the same thing as overlays:
  - `src/aiter-qr-rs-ag` (#8968 + #8509/#9522, 24 files);
  - `src/aiter-qr-rs` (#8968 only).
- This branch uses those overlays and does not duplicate them.

## 3. aiter APIs used [R]

- **#8968:** `qr_reduce_scatter(handle, input, output, cast_bf2half=True)`.
  - `handle` is `QuickAllReduce._ptr`. Allowed world sizes are 4, or 8 on gfx950 only. Dtype fp16/bf16, contiguous, byte counts
    16-B aligned.
  - `input.numel() ≤ W·output.numel()`: ragged input, where the tail reads as zero, so no pad copy is needed.
  - Codec INT4. bf16 is reduced in fp16 when `AITER_QUICK_REDUCE_CAST_BF16_TO_FP16=1`, the default.
  - Graph replay is tested. The C++ checks the world size on the host, before any launch.
  - TP8 hidden 7168 against RCCL:

    | tokens | QR µs | RCCL µs |
    |---|---|---|
    | 4096 | 108.6 | 195.5 |
    | 16385 | 280.3 | 659.7 |

    That interpolates to about 166 against 350 µs at 8K.
  - It needs a rebuild of `module_quick_reduce_scatter` in the container. Without it, the image's 4-rank .so stays loaded.
- **#9522:** `aiter.dist.device_communicators.quick_rs_ag.QuickRsAg(cpu_group, max_bytes, level)`.
  - The constructor is collective over a non-NCCL group. It compiles every kernel it can call and agrees the result across ranks.
  - Ops: `.reduce_scatter(full[T,H])` gives rank r's [T/W, H] rows. `.all_gather(shard[S,H], level=)` gives [W·S, H] in rank
    order.
  - Levels: FP (exact, fp32 sum in rank order); INT8/INT6/INT4 (groups of 16, E5M2 scale); RAW (byte copy, gather only).
  - Every launch is graph-safe.
  - #9522 also hooks `GroupCoordinator.reduce_scatter_tensor` / `all_gather` globally when `AITER_FLY_RS_AG=<level>`, whatever
    `use_custom` says.
  - **ATOM leaves that env unset.** It would reroute every TP RS/AG in the process, and the NCCL baseline with it. ATOM keeps a
    private instance for the row tail instead.
  - The TP8 windows in `RS_AG_POLICIES` are placeholders ("until measured"). The private instance bypasses them.

## 4. Design (branch `infx/k31-tp8dcp8-rowtail-comm`)

### Commit 1: `5267babdd` feat(kimi-k3): row-tail RS/AG on aiter's intranode collectives

**`atom/distributed/tp_row_comm.py` (new): `RowComm(group, backend)`.**
- `reduce_scatter(x, chunk)` and `all_gather(x, site)`. Each call falls back **preferred → ca → NCCL**.
- Backends:
  - **`ca`:** `ca.should_custom_rs(xp, 0)` / `should_custom_ag(x)`, then the group's `use_custom=True` path. bf16, not quantized.
  - **`qr`:** `qr_reduce_scatter` on the group's `qr_comm` handle, ragged (no `_pad_rows` copy). The gate checks the dtype, 16-B
    alignment and `qr_max_size`. Gathers take `ca`.
  - **`fly`:** a private `QuickRsAg(cpu_group, ATOM_K3_ROW_TAIL_MAX_BYTES=256 MiB, level=ATOM_K3_ROW_TAIL_FLY_LEVEL)`.
    - Reduce-scatters run at that level: `fp` (exact) by default, or `int8`/`int6`/`int4`.
    - Gathers run at RAW (exact). The exception: `ATOM_K3_ROW_TAIL_FLY_AG_QUANT=1` quantizes the **MoE-input** gather at the RS
      level.
    - The **residual gather is never quantized**, because it is the residual stream and its error would accumulate over 92
      layers.
- **Rank agreement.** Every gate reads only shape, dtype, size and build state, so every rank takes the same path.
  - The build runs at the first row-tail call (in practice the warm-up / profile forward, which reaches it on all ranks together).
  - Each availability decision (ca present, qr loadable, QuickRsAg importable and supported) is **voted over the CPU group**
    (MIN all-reduce). A backend that one rank cannot build is off on every rank.
  - `qr` is probed with a tiny **ragged** call. A build without #8968 refuses 8 ranks or ragged input on the host, before any
    launch, the same way on every rank, so `qr` ends up off and the calls go through `ca`.
  - `QuickRsAg` agrees its own compile across ranks, and the vote covers its constructor.
- **Graph and compile safety.**
  - No build runs inside a capture or a dynamo trace; those calls go to NCCL until the build has happened.
  - The kernels themselves are graph-safe: `ca` registers through aiter's `capture()`, and `fly` pre-compiles. The row tail is
    never captured today in any case.
- **Logs.** Each `(op, path, shape)` is logged once, for example `Kimi-K3 row tail: reduce_scatter of [8192, 7168]
  torch.bfloat16 via fly(fp)`, plus a build line `Kimi-K3 row tail comm (fly): ca=True qr=False fly=fp`.

**`tp_rows.py`.**
- `TpRowShard(..., row_tail=False)`. With `row_tail=True`, `self.comm = row_tail_comm(group)`, which is cached on the group per
  env setting. It is None unless `ATOM_K3_ROW_TAIL_COMM` names a backend.
- `gather(x, site)` takes a site argument.
- With `comm` None the behaviour is byte-identical: NCCL, `use_custom=False`.
- Qwen4Exp's `_SequenceParallel` is unchanged.

**`models/kimi_k3/model.py`.** `post_attention_forward` builds `TpRowShard(..., row_tail=True)` and gathers the MoE input with
`site=moe_input`.

**`envs.py` + `docs/environment_variables.md`:**

| variable | values | default |
|---|---|---|
| `ATOM_K3_ROW_TAIL_COMM` | `nccl` \| `ca` \| `qr` \| `fly`; a typo raises | `nccl` |
| `ATOM_K3_ROW_TAIL_FLY_LEVEL` | `fp` \| `int8` \| `int6` \| `int4` | `fp` |
| `ATOM_K3_ROW_TAIL_FLY_AG_QUANT` | 0 \| 1 | 0 |
| `ATOM_K3_ROW_TAIL_MAX_BYTES` | bytes | 256 MiB |

The plan's working name `ATOM_K3_ROW_TAIL_CUSTOM_COMM=1` was replaced by a backend choice.

**Tests:**
- `tests/distributed/test_tp_row_comm.py`: 30 CPU tests on 8 threaded fake ranks. They cover:
  - env defaults and typos;
  - caching;
  - `ca` routing and its per-call size fallback;
  - the vote when one rank lacks `ca`;
  - `qr`: ragged input without padding, probe failure, the gfx950 gate, dtype/size fallbacks;
  - `fly`: levels × sites (the residual gather is always RAW), flattening of trailing dims, oversize and dtype fallbacks to
    `ca`, no module, unsupported, and one rank failing to compile (every engine then closed);
  - build deferral under capture;
  - `TpRowShard` wiring with padded rows dropped.
- `tests/models/test_kimi_k3_row_tail.py`: a new layer-level test. All five collectives go through the backend and the layer
  output is **bitwise** equal to NCCL; 4096/4101 tokens, block-closing and mid-block layers.
- `tests/distributed/test_tp_row_comm_gpu.py` (8 GPUs, skipped otherwise): every backend through `RowComm` at [8192|8197|4096,
  7168] and [8192, 3584].
  - Exact paths: within one bf16 rounding; `fly:fp` bitwise.
  - Quantized paths: rel L2 within INT8 0.03 / INT4 0.3.
  - Every gather bitwise.
  - `ATOM_ROW_TAIL_GPU_REQUIRE=ca,qr,fly` turns "not built" into a failure.
- `tools/k3_row_tail_comm_bench.py`: see §6.

### Commit 2: `8351c3823` perf(kimi-k3): overlap the row tail's shared experts + RS on the alt stream

`ATOM_K3_ROW_TAIL_SHARED_OVERLAP=1`, default off. In `row_sharded_moe`, after the MoE-input gather:
1. `alt.wait_stream(current)`.
2. On `alt`: `rows.scatter(shared_experts(h))`.
3. On main: gate → latent down → routed experts.
4. `current.wait_stream(alt)` and `record_stream`.
5. The routed RS → norm/up → fold → residual gather.

Properties:
- The shared RS is issued before the routed RS on every rank, and the main stream waits for it before its own. Two collectives
  are therefore never in flight on the TP communicator at once, for NCCL, `ca`, `qr` and `fly` alike.
- The kernels and inputs are the same, so the output is unchanged.
- The flag is on only with an alt stream (K3 always creates one) and `experts.allows_concurrent_shared_stream`.

Tests: the overlap-on layer is bitwise equal to overlap-off; the test also checks the order of the stream waits and collectives,
and the constructor flag.

### Rebase note

The branch was cut on `eb7eb8507` and rebased onto the r2 agent's final `925494ccf`. That added 3 commits (supersede envs and
tests, black/ruff); there were no conflicts. It was pushed once, after the rebase, with no force-push.

## 5. Expected gain [I] (8K step 396-421 ms; NCCL row tail 1.48 ms per layer, 137-139 ms per step)

| configuration | per-layer collectives (µs, estimate) | Δ step | basis |
|---|---|---|---|
| NCCL (today) | 330 + 307 + 214 + 326 + 306 = 1483 | — | [M] profile |
| `ca` or `fly:fp` (exact) | ~1250-1480 | 0 to −5% | #9522 FP ≈ RCCL at TP8 (pair 775.8 vs 789.9 µs at 16K); aiter: ca "level with RCCL" at TP8 copy-in |
| `qr` (INT4 RS) + `ca`/NCCL AG | RS 166 + 95 + 166, AG 613 → ~1040 | **−10%** | #8968 TP8 interpolated 166 µs at 8K against 330 |
| `fly:int8` RS + exact AG | ~1000-1100 | −9 to −12% | #9522 INT8 2.32× median vs sglang#55911 at TP8 (RCCL ratio not given) |
| `fly:int4` RS + INT4 MoE-input AG + exact residual AG | ~680 | −18 to −20% | #9522 INT4 pair 249 vs RCCL 790 µs at 16K (3.2×) |
| shared overlap alone (NCCL) | hides ≤ 0.47 of 1.14 ms per layer | −8 to −10% | profile §4 #1a |
| shared overlap on top of a faster RS | hides ~0.3 ms per layer | −6 to −7% more | shared branch ≈ GEMM + faster RS |

Combined (realistic, with CU contention between comm and MoE GEMMs discounting the overlap by 25-50%):
- **exact + overlap: −8 to −15% per step (+9-18% prefill rate);**
- **INT8/INT4 RS + overlap: −13 to −17% (+15-20%)**, against −5.8% for "row-shard off".

At ρ≈1, a 15-20% prefill rate gain cuts the queue non-linearly (gap model in the plan). The upper bound stays §4's 139 → 60-75 ms
of collectives, and that needs the quantized MoE-input gather.

## 6. Validation (GPU, to schedule)

All files are new and mine. The r2 agent's `validate/` harness is reused as is.

**Step 1: node benchmark and GPU test, one node, ~45 min, before any server time.**
```bash
cd /shared_nfs/rbrugaro/infx_k31_atom
runner/q <role> rowtail-bench < notes/tp8dcp8/rowtail_comm/bench_node.sh
# -> runs/<UTC>_rowtail-comm-bench/{gpu_test.log,bench.log,bench.json,summary.txt,module_quick_reduce_scatter.so}
```
What it runs, in the nightly1204 image with `src/aiter-qr-rs-ag` mounted, `src/atom-k31-tp8-rowtail-comm` at /app/ATOM/atom, and
the image's `module_quick_reduce_scatter.so` removed so #8968 is rebuilt:
- `pytest tests/distributed/test_tp_row_comm_gpu.py` with `ATOM_ROW_TAIL_GPU_REQUIRE=ca,qr,fly`.
- `torchrun --nproc-per-node 8 tools/k3_row_tail_comm_bench.py`:
  - `--tokens 4096 8192 8197 16384`;
  - `--backends nccl ca qr fly:fp fly:int8 fly:int6 fly:int4`;
  - `--dist randn heavy`.

  It reports, per op: µs, the path that served it, bus GB/s, bitwise against the exact fp32-rank-order reference, rel L2, and a
  finite flag (the fp16-cast overflow check for `qr`). It also reports per-layer and per-step (×92) totals and the speed-up
  against NCCL.
- It keeps the rebuilt #8968 .so for the `qr` server arm.

Pass:
- an exact backend at ≤ 0.75× NCCL layer time at T=8192, with gathers bitwise;
- quantized backends are reported with their error and decided by the GSM8K arms.

**Step 2: server A/B on one node** (the solo-graphs prefill server, R2 override, 136K trace):
```bash
RUNNER=<role> IP=<ip> bash notes/tp8dcp8/rowtail_comm/ab_arms.sh                 # nccl ca flyfp flyfp_ovl nccl_ovl flyint8_ovl
RUNNER=<role> IP=<ip> QR_SO=runs/<UTC>_rowtail-comm-bench/module_quick_reduce_scatter.so \
  bash notes/tp8dcp8/rowtail_comm/ab_arms.sh qr_ovl flyint4_ovl
python3 notes/tp8dcp8/rowtail_comm/rowtail_breakdown.py runs/*_k31-tp8-rowtail-*
grep -h "Kimi-K3 row tail" runs/*_k31-tp8-rowtail-*/solo0/server.log | sort | uniq -c
```
- Each arm is `validate/d5_rowtail_comm.sh` with `TREE=src/atom-k31-tp8-rowtail-comm`, `AITER_OVERLAYS=src/aiter-qr-rs-ag` (the
  NCCL arm too: #9522 changes the stock all-reduce), its own `ROWTAIL_ENV`, `PHASES="warm profile@PROF_CTX=136000"`, and GSM8K
  0 / 100 / 400 (exact / overlap / quantized).
- About 25-45 min per arm, roughly 4-5 h for the six default arms.
- `rowtail_breakdown.py` wraps `driver/ppbench/trace_breakdown.py`. It adds the `quick_rs_ag_*`, `QuickReduceScatter` and custom
  RS/AG kernel names to the collective regex. On 0420Z it gives a median 410.9 ms span and 148 ms of total collectives,
  including the DCP gathers and layer-0 all-reduces.

**Pass (plan D5):** row-tail collectives ≤ 75 ms per 8K step, GSM8K ≥ 0.98 on the kept arm, and the exact arms equal to NCCL
within noise. Then:
- put the winning env into the prefill env of an R2 override;
- launch with `ROWTAIL_AITER=1 PREFILL_ATOM_SRC=$PWD/src/atom-k31-tp8-rowtail-comm` (the hooks are in
  `driver/launch_tp8dcp8.sh`).

## 7. Risks and open points

- **Numerics.**
  - `qr` and the `fly` INT levels are lossy. `qr` also sums in fp16 by default, so a partial above 65504 overflows. That is the
    same codec class as the INT4 all-reduce that "row-shard off" uses, which is itself still pending its D2 GSM8K gate.
  - The bench's `heavy` distribution and `finite` flag probe this; GSM8K 400 decides.
  - The residual gather is never quantized.
- **The overlay changes the stock all-reduce.** `src/aiter-qr-rs-ag` carries #8509/#9522 changes to the quick all-reduce policy
  and kernels. A/B arms must all mount it.
  - For `qr`-only serving, the smaller `src/aiter-qr-rs` (#8968 alone) plus the rebuilt .so avoids that.
  - The `fly` backend needs the full overlay.
- **First-call build.** The `fly` compile and the `qr` probe happen at the first ≥4096-token step, normally the profile/warm-up
  forward. If the server's warm-up stays under 4096 tokens, the first long request pays the compile once. The FlyDSL cache is on
  `$NODE_SCRATCH/flydsl_cache`, so it is paid once per node.
- **CU contention under the overlap.**
  - RCCL and the Lamport kernels on the alt stream compete with the fp4 MoE GEMMs on the main stream; the `fly` grid is 4×CU,
    persistent.
  - There is no circular wait: the GEMM never waits on the collective.
  - Only the A/B shows how much hides.
- **Plan and harness follow-ups (other agents' files, not edited here):**
  - `notes/tp8dcp8/validate/d5_rowtail_comm.sh` defaults `ROWTAIL_ENV` to `ATOM_K3_ROW_TAIL_CUSTOM_COMM=1`, which this branch
    ignores. Pass `ROWTAIL_ENV` (as `ab_arms.sh` does) or change the default to `ATOM_K3_ROW_TAIL_COMM=fly`.
  - `d0_unit_tests.sh` should add `tests/distributed/test_tp_row_comm.py tests/models/test_kimi_k3_row_tail.py` for this tree.
- **Upstream (later, not posted).**
  - The ATOM side is self-contained: `tp_row_comm.py` plus a 2-line model change.
  - It depends on aiter #8968 (open) and #9522 (draft, stacked on open #8509). Upstreaming waits for those to merge and for the
    A/B.
