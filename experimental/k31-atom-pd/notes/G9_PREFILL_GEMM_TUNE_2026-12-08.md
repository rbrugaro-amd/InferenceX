# G9: tuned a8w8_bpreshuffle GEMM rows for the Kimi-K3.1 PP8xTP1 prefill (2026-12-08)

**Result.** There are 7 FlyDSL rows for the full-chunk bucket.
- The 7 shapes covered are the 4 large per-layer dense FP8 GEMMs, MLA q_b, the indexer wq_b, and the layer-0 MLP gate_up.
- Each is 1.36-1.53x faster than aiter's default kernel at real full-chunk M (8084-8189).
- Outputs are allclose to the default kernel, and the error versus an fp32 reference is 0.
- Estimated dense FP8 GEMM time per 8K-token chunk, summed over the model: 403 ms -> 276 ms (-32%), or about 16 ms per PP stage per chunk.
- No module rebuild is needed. One read-only CSV mount enables it.

```
PREFILL_GEMM_MOUNTS="-v /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv:/app/aiter-test/aiter/configs/model_configs/a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv:ro"
```

`source src/gemm-k31-prefill/mounts.env` defines this variable, plus the optional `PREFILL_GEMM_MOUNTS_FULL` (see below).
`driver/serve.sh` was not modified. To wire it, append `$PREFILL_GEMM_MOUNTS` to the prefill `MOUNTS` (serve.sh lines 44-46).

**History.** The first attempt was on node 168, but Slurm preempted that allocation (job 394669) at 08:12. All the work was
redone on node 165 (runner p0), about 2 h of node time. The `infx-g9-tune` container was removed from 165 and the node scratch
was cleaned. I could not check whether a stale `infx-g9-tune` was left on 168, which now belongs to another user's job.

## Files (`/shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/`)

| file | what |
|---|---|
| `a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv` | **recommended**: 7 FlyDSL rows (md5 a6d7d062…) |
| `full/` | optional variant: same 7 rows + 1 CK row for 7168x33792 (CSV md5 8e629776…), plus the two CK modules rebuilt from the prefill image's tables + this CSV (`module_gemm_a8w8_bpreshuffle.so` ae2f26f7…, `_cktile.so` 70f3a29e…) |
| `mounts.env` | `PREFILL_GEMM_MOUNTS` (CSV only) and `PREFILL_GEMM_MOUNTS_FULL` (CSV + both .so) |
| `speedup_table.txt` | paired before/after per (shape, M) |
| `work/` | scripts (`tune.sh`, `job1-4.sh`, `merge.py`, `build_so.sh`, `val.py`), tuner logs and profiles, raw `RES` microbench outputs (`val2_{base,full,csv}.txt`), and shape lists |

## Shapes

The shapes come from prefill0/server.log of run 20261208T0607Z_k31-1p8store-1d16-dspark-c64. It has 114k "not found tuned
config" lines, over 5,823 distinct (M,N,K) (`work/prefill_log_untuned_mnk.txt`).

N x K, with call sites from the K3 table:

| N x K | call site | calls per forward |
|---|---|---|
| 49408x7168 | KDA in_proj | 69 |
| 12288x7168 | shared gate_up + MLA g_proj | 116 |
| 7168x12288 | o_proj | 93 |
| 7168x6144 | shared down | 92 |
| 18432x1536 | MLA q_b | assumed 24 |
| 4096x1536 | indexer wq_b | assumed 24 |
| 67584x7168 / 7168x33792 | dense layer 0 | 1 each |
| 24576x512 | load/warm-up only | not tuned |

Each shape has 765 distinct M values. About 90% of the FLOPs come from the full chunks: M 7680-8192, mostly 8084-8189
(`--max-num-batched-tokens 8192`).

## How aiter looks up M (verified in the image, aiter 0f8e5c18d)

The lookup tries the exact M, then `getPaddedM(gl=0)`, then `getPaddedM(gl=1)`.
- gl=1 rounds up to the next power of two.
- gl=0 is finer: 8084->8192, 5000->5120, 7000->7040.

So one row keyed **M=8192** serves every M in 4097..8192 that has no row of its own, which includes all the full chunks.

**Pitfall found.** The first CK rows were tuned at M=8192 exactly. They were 1.1-1.3x faster at M=8192 and M=6144/7680, but
**2.5-3x slower than default at M not divisible by 256**, for example 49408x7168 at M=8084: 6786 us vs 2908 us. Those
non-aligned values are exactly the real chunk M. The final rows were therefore tuned at a non-aligned **M=8139** (the
middle of 8084-8189) and stored under key M=8192 (`RELABEL=8139:8192` in `merge.py`). They were validated at 11 M values
from 4096 to 8192.

## Where the rows go (verified in the image)

At import, aiter merges `aiter/configs/a8w8_bpreshuffle_tuned_gemm.csv` with every
`aiter/configs/model_configs/*a8w8_bpreshuffle_tuned_gemm*.csv` into `/tmp/aiter_configs/a8w8_bpreshuffle_tuned_gemm.csv`. That
merged file is the one named in the prefill warnings. The new file name matches the glob, so its rows are **added** to the
image's 5,009 rows; nothing is replaced. None of the 7 or 8 keys exist in the image (`merge.py` checks this; duplicate keys
would raise).

FlyDSL rows dispatch through `gemm_a8w8_bpreshuffle_flydsl` and need no module rebuild. A CK row needs the CK module rebuilt,
because the CK dispatch table is compiled into the .so. That is why the `full/` variant ships the two .so. The prefill image's
.so differ from the decode image's (ccd983de vs c9e0323e), so never mount the gemm-v2 decode .so on the prefill.

## Method

1. Tuner: `csrc/ck_gemm_a8w8_bpreshuffle/gemm_a8w8_bpreshuffle_tune.py -k --mp 8` in container `infx-g9-tune` (prefill image).
   - The tune modules were prebuilt first (about 8 min).
   - `--libtype ck,cktile` took 686 s for 8 shapes.
   - `--libtype flydsl` took 902 s for 7 shapes, run with the FlyDSL compile cache warm. The first FlyDSL pass was stopped:
     the 7168x33792 candidates compile very slowly (about 40 per minute), so FlyDSL was not tuned for that shape.
2. `merge.py` keeps the fastest row per key across passes. FlyDSL won all 7 shapes it ran on; CK won 7168x33792.
3. `val.py` microbench on one GPU per shape.
   - Op: the production op `aiter.gemm_a8w8_bpreshuffle`, the one ATOM's ptpc_fp8 linear calls.
   - Data: per-token FP8 activations; weights preshuffled (16,16) with per-channel scales, rotated across 2-8 copies to defeat the MALL.
   - Timing: CUDA-graph replay, 4 x nw calls per replay, 20 replays after 3 warm-ups.
   - Inputs are seeded identically for base and tuned (checked by checksum).
   - Base saves every output. Tuned compares with `torch.allclose(rtol=2e-2, atol=2e-2)` and also reports max |diff| and the error rate versus an fp32 reference.
   - The table below is a **paired** run: base, then full, then csv-only, back to back on the same GPU (`work/job4.sh`).

## Before/after (us per call; MI355X gfx950; node 165; paired run)

Full-chunk M (the bucket these rows target):

| N x K | M=8084 base -> tuned | M=8139 | M=8189 | M=8192 | x (mean 8084-8189) | kernel |
|---|---|---|---|---|---|---|
| 49408x7168 | 3012 -> 1968 | 2980 -> 1977 | 3050 -> 2050 | 2807 -> 1989 | **1.51** | flydsl 8w 256x256x128 |
| 12288x7168 | 701 -> 487 | 730 -> 488 | 734 -> 489 | 646 -> 489 | **1.48** | flydsl 8w 256x256x128 |
| 7168x12288 | 668 -> 482 | 671 -> 510 | 704 -> 487 | 618 -> 487 | **1.38** | flydsl 8w 256x256x128 |
| 7168x6144 | 357 -> 260 | 357 -> 262 | 358 -> 264 | 335 -> 264 | **1.36** | flydsl 8w 256x256x128 |
| 18432x1536 | 311 -> 214 | 310 -> 215 | 310 -> 217 | 292 -> 218 | **1.44** | flydsl 160x192x128 |
| 4096x1536 | 74.5 -> 52.4 | 73.6 -> 53.2 | 74.4 -> 53.8 | 68.4 -> 53.8 | **1.40** | flydsl 8w 256x256x128 |
| 67584x7168 | 4184 -> 2672 | 4132 -> 2692 | 4039 -> 2709 | 3832 -> 2710 | **1.53** | flydsl 8w 256x256x128 |
| 7168x33792 (full/ only) | 1972 -> 1898 | 1899 -> 1728 | 2097 -> 1740 | 1829 -> 1659 | 1.11 | ck 256x128x256x256 |

The tuned column is the CSV-only variant, except for 7168x33792, which only the `full/` variant changes.

Other M values in the bucket (CSV-only variant), speedup x:

| N x K | 4224 | 4881 | 5000 | 6144 | 6825 | 7680 |
|---|---|---|---|---|---|---|
| 49408x7168 | 1.39 | 1.52 | 1.51 | 1.33 | 1.47 | 1.48 |
| 12288x7168 | 1.22 | 1.39 | 1.41 | 1.27 | 1.38 | 1.23 |
| 7168x12288 | 1.41 | 1.22 | 1.22 | 1.28 | 1.49 | 1.23 |
| 7168x6144 | 1.39 | 1.20 | 1.00 | 1.26 | 1.43 | 1.22 |
| 18432x1536 | 1.39 | 1.35 | 1.35 | 1.28 | 1.28 | 1.22 |
| 4096x1536 | 1.02 | 1.08 | 1.15 | 1.18 | 1.36 | 1.23 |
| 67584x7168 | 1.36 | 1.55 | 1.46 | 1.42 | 1.51 | 1.54 |

- M=4096 has no row and stays on the default kernel. Its ratio is 0.99-1.00, which serves as the noise control.
- Single measurements vary by about ±5-10% between runs.
- An earlier unpaired run once showed 4096x1536 at M=4224 at 0.79x. The paired run measured 1.02x at that M.

**Correctness.** All 77 tuned (shape, M) points are `allclose(rtol=2e-2, atol=2e-2)` to the default kernel's output:
- max |diff| is 0.0156-0.031, i.e. 1-2 bf16 ulps at |out| ~ 1-4;
- the fp32-reference error rate is 0 for both default and tuned;
- graph replay is bit-identical to eager.

The CK 7168x33792 row is bit-exact with the default.

**Per 8K-token chunk.** Multiplying the per-call times by calls per forward gives 403.2 ms of dense FP8 GEMM before, about
50 ms per PP stage. With the CSV-only variant it is 275.5 ms (-32%), with the full variant 280.9 ms. The full variant's single
extra row is within noise.
- The counts are the K3 layer counts.
- 18432x1536 and 4096x1536 are assumed to be 24 MLA layers each.
- MoE, attention and BF16 GEMMs are not included.

## How to enable

1. `source /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/mounts.env`.
2. Add `$PREFILL_GEMM_MOUNTS` to the prefill container's mounts (prefill image `k3pd-atom-pp8-radix:main-pp` only).
3. Check:
   - the prefill log has no more `not found tuned config ... M:80xx, N:{49408,12288,7168,4096,18432,67584}` lines;
   - for full chunks, `AITER_LOG_TUNED_CONFIG=1` prints `found padded_M: 8192 ... libtype is flydsl`.

Lines for M <= 4096 will remain, because those buckets were not tuned.

## Risks / caveats

- **Only the full-chunk bucket is tuned.**
  - M <= 4096 (the t2/t3 shape lists in `work/untuned_t{2,3}.csv`) still uses the default kernels. That is about 10% of the GEMM FLOPs.
  - The same flow applies there: tune at a non-aligned M, then relabel to the power-of-two key.
  - At M <= 4096 the FlyDSL pass is cheaper; at the large-K shapes it is slow.
- **FlyDSL JIT at first use.** The 7 FlyDSL kernels are not in the image's AOT/FlyDSL cache, so each PP rank JIT-compiles the
  ones it uses on its first full chunk. That costs about 1-2 s per kernel, paid once per container start (eager mode, so it
  is not hidden by graph capture).
  - Run a warm-up or the prefill gate before measuring.
  - If an aiter/FlyDSL run-only mode were ever enabled, these rows would need the AOT prebuild.
- **Image-specific.** The rows assume aiter 0f8e5c18d, gfx950 and cu_num 256. For `PREFILL_GEMM_MOUNTS_FULL`, the .so were
  built from this exact image's tables. Mount all three files together, never the CSV without the .so, and never on another image.
- Do not combine `PREFILL_GEMM_MOUNTS_FULL` with the decode's `GEMM_MOUNTS` .so on the same container.
- The CSV-only file can coexist with the gemm-v2 decode CSV: the keys do not overlap.
- The lookup cache `get_GEMM_config_with_quant_type` is an `lru_cache(1024)`, and the prefill's roughly 6,900 distinct keys
  thrash it. That costs only some CPU per call (a dict lookup plus an INFO log line). This is unchanged by this work and is
  not a correctness issue.

---

# v2 (node 235, 16:24-18:16 UTC): the M <= 4096 buckets

**Result.** `src/gemm-k31-prefill/v2/a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv` (md5 54e076fe…) has **60 rows**:
- the 7 v1 M=8192 rows, byte-identical to v1;
- 53 new FlyDSL rows, at keys M=16, 32, 64, …, 4096 for the 7 shapes. 18432x1536 is tuned only at 512-4096; the image already has rows up to 384.

The file is CSV only, with no .so. It uses the same in-container file name as v1, so mount v2 *instead of* v1.
v1 (`../a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv`) is unchanged.

```
PREFILL_GEMM_MOUNTS="-v /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/v2/a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv:/app/aiter-test/aiter/configs/model_configs/a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv:ro"
```
(also in `v2/mounts.env`)

## Method (in `v2/work/`)

- **Buckets.** Every M in (B/2, B] reaches the key B through getPaddedM, so each bucket was tuned at two non-aligned real M:
  - p25 and p75 of the prefill log's M distribution;
  - for example, B=4096 at M 2786 and 3663, and B=256 at M 158 and 223 (`untuned_b*.csv`).
- **Tuner.** `--libtype flydsl -k --mp 8`, one run per bucket (`tune.sh`), with the FlyDSL compile cache on node NVMe.
  - Bucket 4096 took 41 min: it compiled the catalog.
  - Each later bucket took 5-16 min.
- **Selection.** `select.py` reads each bucket's full profile. It picks the kernel with the smallest worst-case regret over both tuning M, rather than the winner at a single M.
- **Validation.** `val.sh` runs base then tuned, back to back on the same GPU, one shape per GPU, at 56 real M values:
  - the p10/p25/p50/p75/p90 values of every bucket, plus each bucket key, plus 8139;
  - the tuned run uses the full 65-row candidate.
- **Pruning.** `prune.py` keeps a row only if, over the validated M in its bucket, the geomean speedup is at least 1.05x, the worst M is at least 0.95x, and every output is allclose.
  - 5 rows were dropped: 7168x6144, 7168x12288 and 12288x7168 at b64 (about 1.0x), 4096x1536 at b1024 (geomean 1.06, min 0.93), and 12288x7168 at b256 (0.91x at M=256).
- **Correctness.** All 360 tuned (shape, M) points are allclose(rtol=2e-2, atol=2e-2) to the default kernel's output. Max |diff| is ≤0.031 (1-2 bf16 ulps), and the fp32-reference error is 0.
- **v1 rows re-checked in this run (M=8139).** 1.36-1.48x, unchanged:

| N x K | 49408x7168 | 12288x7168 | 7168x12288 | 7168x6144 | 18432x1536 | 4096x1536 | 67584x7168 |
|---|---|---|---|---|---|---|---|
| base -> tuned (us) | 2979 -> 2022 | 712 -> 483 | 713 -> 498 | 358 -> 261 | 327 -> 221 | 74.8 -> 53.2 | 3964 -> 2681 |

## Speedup per bucket

Geomean of base/tuned over the validated real M in the bucket. "-" means the row was dropped; that bucket stays on the default kernel.

| N x K | b16 | b32 | b64 | b128 | b256 | b512 | b1024 | b2048 | b4096 |
|---|---|---|---|---|---|---|---|---|---|
| 49408x7168 | 1.13 | 1.24 | 1.40 | 2.28 | 2.63 | 1.30 | 1.24 | 1.40 | 1.48 |
| 12288x7168 | 1.18 | 1.36 | - | 1.43 | - | 1.08 | 1.25 | 1.22 | 1.36 |
| 7168x12288 | 1.64 | 1.43 | - | 1.41 | 1.44 | 1.22 | 1.07 | 1.33 | 1.35 |
| 7168x6144 | 1.56 | 1.33 | - | 1.31 | 1.31 | 1.22 | 1.08 | 1.30 | 1.30 |
| 4096x1536 | 1.25 | 1.14 | 1.22 | 1.40 | 1.48 | 1.75 | - | 1.15 | 1.29 |
| 18432x1536 | | | | | | 1.37 | 1.22 | 1.21 | 1.34 |
| 67584x7168 | 1.05 | 1.06 | 1.13 | 1.72 | 2.27 | 1.11 | 1.32 | 1.44 | 1.50 |

Per-M detail is in `v2/speedup_table_v2.txt` (prune output). The raw RES lines are in `v2/work/val_v2_{base,tuned}.txt`.

Points to note:
- 49408x7168 and 67584x7168 at M 140-241 run 2.3-3.4x faster. The default kernel is poor there.
- A few single M sit at or just below 1.0 inside kept buckets: 7168x6144 and 7168x12288 at M=512 (0.96), 7168x12288 at M=607 (0.98), and 67584x7168 at M=35 (0.95).

## Not tuned

- 7168x33792: dense layer 0, 1 layer. Its FlyDSL compiles are very slow.
- 24576x512: warm-up only.
- M < 9.

## Risks (in addition to v1)

- 60 FlyDSL kernels JIT-compile on first use in each PP rank: about 1-2 s each, only for the shapes and buckets that rank actually hits. Warm up before measuring.
- Node 235 cleanup: the `infx-g9-*` containers and `/mnt/m2m_nobackup/rbrugaro/infx_k31/g9v2` (FlyDSL cache, saved outputs) were removed.

---

# v3 (node 040, 18:58-19:50 UTC): the 16384 bucket, for 16K prefill chunks (`--max-num-batched-tokens 16384`)

**Result.** `src/gemm-k31-prefill/v3/a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv` (md5 e1b43edf…) has 66 rows:
- the 60 v2 rows, byte-identical to v2;
- 6 new FlyDSL rows at key M=16384. Every M in 8193..16384 without a row of its own reaches that key, through gl=1 padding.

The file is CSV only. It uses the same in-container file name as v1/v2, so mount it **instead of** them:
```
PREFILL_GEMM_MOUNTS="-v /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/v3/a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv:/app/aiter-test/aiter/configs/model_configs/a8w8_bpreshuffle_tuned_gemm_kimik31prefill.csv:ro"
```
(also in `v3/mounts.env`)

**Method.** Same as v2 (`v3/work/`).
- **Tuning:** `untuned_b16384.csv` covers the 7 shapes at M 12000 and 16200. The FlyDSL tune took 49 min on a cold cache.
- **Selection:** `select.py`, minimum worst-case regret over both tuning M.
- **Validation:** `val.sh`, base then tuned, paired on the same GPU, at M 8300, 9500, 11000, 12000, 13777, 15000, 16200, 16300 and 16384. Three v2-bucket M values (190, 3244, 8139) were re-checked.
- **Pruning:** `prune.py` keeps a row only with geomean ≥1.05x, every M ≥0.95x, and all outputs allclose.

| N x K | geomean x | min x | per M (8300 / 9500 / 11000 / 12000 / 13777 / 15000 / 16200 / 16300 / 16384) |
|---|---|---|---|
| 49408x7168 | 1.46 | 1.40 | 1.47 1.42 1.45 1.42 1.56 1.49 1.47 1.49 1.40 |
| 12288x7168 | 1.40 | 1.32 | 1.40 1.38 1.40 1.45 1.34 1.39 1.47 1.46 1.32 |
| 7168x12288 | 1.39 | 1.32 | 1.33 1.37 1.48 1.35 1.42 1.41 1.44 1.44 1.32 |
| 7168x6144 | 1.39 | 1.31 | 1.43 1.31 1.40 1.31 1.44 1.42 1.41 1.45 1.34 |
| 18432x1536 | 1.36 | 1.26 | 1.40 1.32 1.37 1.42 1.37 1.38 1.39 1.38 1.26 |
| 4096x1536 | 1.32 | 1.24 | 1.24 1.30 1.35 1.37 1.32 1.36 1.36 1.36 1.24 |
| 67584x7168 | **dropped** | | 1.50 1.41 1.54 1.45 1.54 1.51 up to M=15000, then **raises** |

All points are allclose to the default output. The v2 rows re-checked in the same run were unchanged: for example, at M=8139 the speedups are 1.39-1.47x.

## 67584x7168 (dense layer-0 gate_up, PP rank 0 only) at M > 15887

- **FlyDSL refuses.** `gemm_a8w8_bpreshuffle_8wave` raises `M=16200 N=67584 K=7168 overflows 32-bit buffer indexing`, because M*N*2 ≥ 2^31. A tuned row would crash the prefill on a 16K chunk, so the row was removed after pruning. The pre-drop candidate is in `v3/work/cand_v3_pruned_before_67584_drop.csv`. Layer 0 keeps aiter's default CK kernel.
- **The default CK kernel itself looks numerically wrong there.** At M=16200 and 16300, 0.35% and 0.52% of the output elements are more than 5% off the fp32 reference. Every other measured point has err 0, including M=16384. This is the same int32 range, so it is probably an indexing overflow at non-aligned M.
  - It affects only layer 0's gate_up for 16K chunks with more than 15887 tokens.
  - I have not confirmed it beyond this microbench.
  - Check it before trusting 16K-chunk accuracy, for example with a GSM8K gate at 16K or by comparing the two row halves of the output.
  - The 8K setting is not affected.
- 49408x7168 at M=16384 is 1.62e9 bytes, which is below the limit, so it is fine.

# Upstream to ROCm/aiter (tracker row 8)

**Format.** The CSV already matches aiter's model_configs format. I checked it against `a8w8_bpreshuffle_tuned_gemm_kimik3.csv` in the image:
- same 14 columns in the same order: `gfx,cu_num,M,N,K,q_dtype_w,libtype,kernelId,splitK,us,kernelName,tflops,bw,errRatio`;
- same dtypes; keys are gfx950 / 256 CUs.

The matching untuned list (`M,N,K,q_dtype_w`, the shipped `a8w8_bpreshuffle_untuned_gemm_<model>.csv` convention) is `v3/a8w8_bpreshuffle_untuned_gemm_kimik31prefill.csv`.

**Reproduce.**
- v1: `work/` (`tune.sh`, `job1-4.sh`, `merge.py`, `build_so.sh`, `val.py`).
- v2: `v2/work/` (`tune.sh`, `select.py`, `val.sh`, `prune.py`, `final.sh`, tuner logs, full profiles `profile_b*.csv`, raw `val_*` results).
- v3: `v3/work/` (the same scripts plus `fmt.sh`).

**Re-check on aiter main before a PR.**
1. **Naming.** aiter keeps one table per model family. The earlier K3 PR appended to `a8w8_bpreshuffle_tuned_gemm_kimik3.csv` and `a8w8_bpreshuffle_untuned_gemm_kimik3.csv`, as agreed in the #6959 review. Either append these rows there, since K3.1 has the same shapes, or use `a8w8_bpreshuffle_tuned_gemm_kimik31.csv`. Make sure no key collides with main's kimik3 rows, because aiter raises on duplicate keys.
2. **FlyDSL `kernelId` and `kernelName`.**
   - `kernelId` is an index into the FlyDSL candidate catalog. Confirm it is still the same kernel on main, or that main dispatches FlyDSL by `kernelName`.
   - Some names use the catalog's own `bpreshuflle` spelling.
   - Re-run main's tuner `--run_config` on the CSV to confirm each row resolves and runs.
3. **Re-time on main's image.** The default kernels and the FlyDSL catalog may have changed, so rows below 1.05x must be pruned again. Our numbers are aiter 0f8e5c18d on MI355X.
4. **The `us` column.** Each row's `us` is the tuner time at the representative non-aligned M (8139, 16200, the p75 M of the bucket), stored under the power-of-two key. Say so in the PR text. Upstream tables usually tune at the key M itself, and for CK that is what made the M=8192-tuned CK rows 2.5-3x slower at real M.
5. **getPaddedM.** Check that main still pads `(None, gl0, gl1)` the same way. The rows rely on gl=1 next-power-of-two padding.
6. **67584x7168 at large M.** Report the 32-bit FlyDSL limit and the default-CK error at M > 15887 as a separate issue.

---

# D2 / D3 / P4 (node 078, 2026-12-09 02:32-03:03 UTC): decode bf16 + fp8, prefill bf16 (KERNEL_WORK_SCOPE items)

## Shapes

**Decode** (from decode0/server.log of the c64 run 20261208T2317Z and the c128 run 20261209T0043Z). Decode runs CUDA graphs on a
fixed ladder, so M is exact:
- drafter: M = 4 × bs, giving 4, 8, 16, 32, 64;
- target: M = 5 × bs, giving 5, 10, 20, 40, 80, plus 128.

D2, bf16 (`bf16_tuned_gemm.csv`, "using torch solution"):

| N x K | M |
|---|---|
| 28672x7168, 7168x14336, 7168x6144 | 4, 8, 16, 32, 64 |
| 8192x7168 | 4, 8 |
| 12288x128 | 5, 20, 40, 80 |

D3, fp8 a8w8_bpreshuffle:
- 4096x1536 at M 5, 10, 20, 40, 80, 128.
- Not tuned: the other fp8 misses (7168x12288, 12288x7168, 7168x6144, 67584x7168, 7168x33792 at M=64/128, and 24576x512 at M=512) appear once per rank at warm-up sizes, not on the decode ladder.

**Prefill P4** (from prefill0 of the c128 run). Prefill is eager, so M is arbitrary:
- 12288x128 has 380 distinct M up to 8192;
- lm_head 163840x7168 has M 1..15.

No other bf16 shapes were reported untuned.

## Method (same rules as G9 v2/v3)

**Tuners**
- bf16: `csrc/gemm_a16w16/gemm_tuner.py` with all libtypes plus `--with-hipblaslt`. The FlyDSL catalog was pruned to the 1,113 kernels of aiter's gfx950 tables, using the endpoints `prune_bf16.py` and the allow list (copied).
- fp8: `gemm_a8w8_bpreshuffle_tune.py --libtype flydsl -k`.
- Containers used:
  - decode: decode image + `GEMM_MOUNTS`;
  - prefill: prefill image, no mounts.
- D2 ran on GPUs 0-3 alongside D3, then P4, on GPUs 4-7.
- Times: D2 21 shapes 28 min; D3 6 shapes 7 min; P4 30 shapes 21 min.

**Selection**
- Decode: the tuner winner at the exact ladder M.
- Prefill: per power-of-two bucket, the minimum worst-case regret over two non-aligned tuning M, stored under the bucket key. aiter's bf16 lookup pads M the same way as a8w8 (exact, gl0, gl1).
- Rows whose winner is `torch` (the default) were dropped.
- Keys already in the merged table were skipped. For decode that table includes the mounted K3 dp16 tables, so the decode CSVs add only missing keys.

**Validation**
- Base then tuned, back to back on the same GPU.
- Op: the production op, `tgemm.mm` (bf16) or `gemm_a8w8_bpreshuffle`.
- Timing: CUDA-graph replay.
- Checks: allclose(2e-2) against the saved default output, plus the error rate versus an fp32 reference.
- M values: decode at the ladder M; prefill at 35 real M for 12288x128 and M 1..16 for lm_head.

**Pruning**
- Decode (exact M): keep a row only if it is ≥1.05x, allclose, and adds no fp32-reference error.
- Prefill: keep a bucket row only if the geomean is ≥1.05x, every M is ≥0.95x, and every point is allclose with no added error.
- Several bf16 splitK FlyDSL rows (ks2/ks4) were allclose but had err 0.007-0.015 against the fp32 reference, versus 0 for the default. They were dropped: 7168x6144 M=16/32/64 and 7168x14336 M=32/64.

## Results

**D2: decode bf16, 11 rows** (`src/gemm-k31-decode/kimik31decode_bf16_tuned_gemm.csv`, md5 dfc46c0a…). Per call, us:

| N x K | M=4 | M=8 | M=16 | M=32 | M=64 |
|---|---|---|---|---|---|
| 28672x7168 | 63.5 -> 59.0 (1.07) | - | - | - | 74.8 -> 70.7 (1.06) |
| 7168x14336 | 33.7 -> 31.7 (1.06) | - | - | - | - |
| 7168x6144 | 18.2 -> 15.1 (1.21) | 19.4 -> 16.9 (1.15) | - | - | - |
| 8192x7168 | 22.0 -> 18.6 (1.18) | 22.8 -> 19.2 (1.19) | | | |
| 12288x128 | M=5: 3.67 -> 2.16 (1.70) | M=20: 3.55 -> 2.27 (1.56) | M=40: 3.90 -> 2.54 (1.54) | M=80: 4.51 -> 3.04 (1.48) | |

"-" means not kept (below 1.05x, or dropped for the error rule).

The drafter dense GEMMs are already near HBM bandwidth with the default torch/hipBLASLt (28672x7168 at M=4 is about 6.5 TB/s), so the headroom is small. That shape at M=8/16/32 is 1.00-1.03x. D2's "~6.8%" share needs other levers: fusion, or fp8 drafter weights.

**D3: decode fp8 4096x1536, 6 rows** (`src/gemm-k31-decode/a8w8_bpreshuffle_tuned_gemm_kimik31decode.csv`, md5 8d1e7a1e…):

| M | 5 | 10 | 20 | 40 | 80 | 128 |
|---|---|---|---|---|---|---|
| us | 3.91 -> 2.91 (1.34) | 3.91 -> 2.95 (1.33) | 4.15 -> 3.10 (1.34) | 4.15 -> 3.45 (1.20) | 5.93 -> 4.31 (1.38) | 5.21 -> 3.77 (1.38) |

All rows are FlyDSL.

**P4: prefill bf16, 10 rows** (`src/gemm-k31-prefill/bf16/kimik31prefill_bf16_tuned_gemm.csv`, md5 89d518db…).

12288x128, geomean speedup per bucket (min in parentheses):

| bucket | b16 | b32 | b64 | b128 | b256 | b512 | b1024 | b2048 | b4096 | b8192 | b16384 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| speedup | 2.14 (1.82) | 1.93 (1.89) | 1.64 (1.40) | 1.59 (1.48) | 1.25 (1.20) | 1.29 (1.20) | 1.26 (1.13) | 1.11 (1.05) | dropped (0.73) | dropped (min 0.86) | 1.31 (1.10) |

lm_head 163840x7168:
- M=1 is 1.16x (kept).
- M 2-16 is 1.00-1.04x (dropped): lm_head is weight-read bound at about 7 TB/s already.

Per-M detail is in `speedup_bf16.txt` / `speedup_fp8.txt`. Scripts, logs and profiles are in `src/gemm-k31-decode/work/` and `src/gemm-k31-prefill/bf16/work/`.

## Enable

**Decode:** `source src/gemm-k31-decode/mounts.env` and add `$DECODE_GEMM_K31_MOUNTS` to the decode mounts, **in addition to** `GEMM_MOUNTS`. The files hold new keys only.
```
DECODE_GEMM_K31_MOUNTS="-v /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-decode/kimik31decode_bf16_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/kimik31decode_bf16_tuned_gemm.csv:ro -v /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-decode/a8w8_bpreshuffle_tuned_gemm_kimik31decode.csv:/app/aiter-test/aiter/configs/model_configs/a8w8_bpreshuffle_tuned_gemm_kimik31decode.csv:ro"
```

**Prefill:** `source src/gemm-k31-prefill/bf16/mounts.env` and add `$PREFILL_BF16_GEMM_MOUNTS` next to the fp8 `PREFILL_GEMM_MOUNTS` (v3). It is a separate file.
```
PREFILL_BF16_GEMM_MOUNTS="-v /shared_nfs/rbrugaro/infx_k31_atom/src/gemm-k31-prefill/bf16/kimik31prefill_bf16_tuned_gemm.csv:/app/aiter-test/aiter/configs/model_configs/kimik31prefill_bf16_tuned_gemm.csv:ro"
```

## Risks

- **JIT at first use.** FlyDSL rows compile on first use per rank. On decode that happens during CUDA-graph capture; the decode mounts a writable node FlyDSL cache.
- **hipBLASLt rows key on `solidx`, which is specific to the hipBLASLt version.** Two such rows exist:
  - prefill 12288x128 b1024 and b16384;
  - decode 28672x7168 M=64.

  They are valid for this image only.

## Upstream (tracker rows 19-20)

**Format.** The headers match aiter's own tables:
- bf16: `gfx,cu_num,M,N,K,bias,dtype,outdtype,scaleAB,bpreshuffle,libtype,solidx,splitK,us,kernelName,err_ratio,tflops,bw`, the same as the kimik3 bf16 tables;
- fp8: the a8w8 14 columns.

Untuned lists are next to each tuned file: `*_bf16_untuned_gemm.csv` and `a8w8_bpreshuffle_untuned_gemm_kimik31decode.csv`.

**Re-check on aiter main before a PR:**
- the same items as the G9 fp8 list above;
- hipBLASLt `solidx` against main's hipBLASLt;
- the FlyDSL hgemm catalog names still resolve (`get_flydsl_hgemm_kernel_params`);
- likely merge targets: decode rows into `kimik3_bf16_tuned_gemm.csv` / `a8w8_bpreshuffle_tuned_gemm_kimik3.csv`, or a new kimik31 table;
- the K3 dp16 decode rows these files complement are not on main yet (endpoints PR draft).

---

# P7 (node 078, 2026-12-09 03:11-03:26 UTC): 67584x7168 fp8 a8w8 bpreshuffle at M > 15,887. Result: v3_1

Shape: the Kimi-K3.1 dense layer-0 gate_up (PP rank 0 only), N=67584, K=7168, per-token fp8, bf16 output. It matters for 16K
prefill chunks. Files are in `src/gemm-k31-prefill/p7/`:
- `issue_repro.py`: minimal standalone repro;
- `repro.py` / `repro.log`: full repro with dispatched kernel names, split-M and FlyDSL variants;
- `val31.py` + `job3.sh`: production op with v3 and v3_1 mounted;
- `profile_p7.csv`: every CK and CK-tile candidate at M 16200/16300, with errRatio.

## Findings

**1. Default dispatch (no tuned row) corrupts whole output rows.** It runs the CK heuristic kernel
`ck::kernel_gemm_xdl_cshuffle_v3_multi_d_b_preshuffle_2lds<…, GemmSpecialization 7 (MNKPadding), 256 threads, 128x128x128 tile, …, BlockGemmPipelineVersion 2>`.
The aligned-M case dispatches the same tile with GemmSpecialization 0. Rows are corrupted exactly when **M % 128 != 0 and
ceil(M/128)·128·N·2 bytes > 2^31**, which for this N means M in (15872, 16384) and not 128-aligned:

| M | M%128 | padded bytes | bad outputs (>5% vs fp32) | bad rows |
|---|---|---|---|---|
| 15800 | 56 | 2.145e9 < 2^31 | 0 | |
| 15872 / 16000 / 16384 | 0 | any | 0 | |
| 15887 | 15 | 2.163e9 | 0.708% | 113 rows, 0..112 (whole rows, max abs err 5.5) |
| 16200 | 72 | 2.197e9 | 0.346% | 57 rows, 312..368 |
| 16300 | 44 | 2.215e9 | 0.515% | 85 rows, 412..496 |

- The bad rows are near the start of the output, not the end. That looks like a 32-bit wrap of the padded-tile store or epilogue offsets.
- It is silent: no error is raised.
- In the tuner (`profile_p7.csv`), **all 159 CK (`ck`) bpreshuffle instances** fail at M=16200 and 16300: 149 have errRatio 0.9957 and 10 fail to run. The whole CK v3 bpreshuffle family is affected, not just the heuristic pick.

**2. The FlyDSL 8-wave kernels refuse.** `flydsl_bpreshuffle_8w_*` raises
`ValueError: [FlyDSL 8wave] M=… N=67584 K=7168 overflows 32-bit buffer indexing` for M·N·2 ≥ 2^31 (M ≥ 15888). That is
explicit, but it is a crash if a tuned row selects it.

**3. Our v1/v2/v3 tables hit item 2.**
- `getPaddedM` gl=1 **caps at 8192** for M > 8192: for 8200, 9000, 12000, 15000 and 16257 it returns gl0 8320, 9088, 12032, 15104, 16384, and gl1 8192.
- So any M from 8193 to 16384 whose exact and gl0 (multiple of 128) keys have no row uses the **M=8192 row**, which for 67584x7168 is the 8wave kernel.
- With v3 mounted, the production op raised for every tested M from 15888 to 16384 (`job3.sh`). Any 16K chunk with more than 15887 tokens would crash PP rank 0. 8K chunks, and the 15872-token A/B chunk, are unaffected.
- **Correction to the v3 section above:** the v3 "16384-bucket" rows only serve M whose gl0 key is 16384 (16257..16384) or exact matches. M 8193..16256 run the M=8192 rows. v3's validation at 8300..15000 therefore measured the M=8192 rows, which are correct and 1.3-1.5x there. The numbers stand; the bucket description was wrong.

**4. What is correct and fast for M in (15887, 16384]:**

| option | correct? | us at M=16200 (default 7985) |
|---|---|---|
| FlyDSL non-8wave `flydsl_bpreshuflle_160x192x128_F8_F8_B16_1x1x4x2_default` | yes, at every M tested (15800..16384) | **6087 (1.31x)** |
| CK-tile: all 259 instances | errRatio 0 | best `a8w8_bpreshuffle_cktile_…_128x192x128…`, 6712 (1.19x); needs a .so rebuild |
| CK (`ck`), all 159 instances | **no** (see item 1) | – |
| split M into 2 calls of the default kernel into one buffer (`gemm_a8w8_bpreshuffle_out` on row slices) | yes | 7703 |
| split M + `torch.cat` | yes | 9318 |

## Fix shipped: v3_1

`src/gemm-k31-prefill/v3_1/` (md5 959ff0d7…) is v3 plus 4 rows for 67584x7168, using the 160x192 kernel at the gl0 keys
**16000, 16128, 16256 and 16384**. They cover every M from 15873 to 16384.

Production op with v3_1 mounted: M 15887-16384 all have error 0 against fp32, at 5.8-6.2 ms. That is 1.23-1.47x versus the
default kernel, which is also wrong at non-aligned M there. M ≤ 15872 is unchanged and keeps the 8w row. Details:
`v3_1/speedup_table_v3_1.txt`. `v3_1/mounts.env` gives the same `PREFILL_GEMM_MOUNTS` name, pointing at v3_1; the launcher now
defaults to it (coordinator).

## Draft aiter issue

> **Title:** gemm_a8w8_bpreshuffle: CK path silently corrupts output rows when padded M·N·2 > 2^31 (e.g. N=67584, K=7168, M=16200); FlyDSL 8-wave rejects; getPaddedM gl1 caps at 8192
>
> **Env:** MI355X (gfx950), aiter 0f8e5c18d, ROCm 7.x. Kimi-K3.1 dense MLP gate_up, fp8 per-token activations / per-channel weights, `shuffle_weight(layout=(16,16))`, bf16 out.
>
> **Repro:** `python3 issue_repro.py` (attached; ~40 lines, 1 GPU).
> With no tuned row, `aiter.gemm_a8w8_bpreshuffle` dispatches the CK heuristic kernel `kernel_gemm_xdl_cshuffle_v3_multi_d_b_preshuffle_2lds` (MNKPadding, 128x128x128 tile, pipeline v2).
> For M % 128 != 0 with ceil(M/128)·128·N·2 > 2^31 bytes, whole output rows are wrong and no error is raised:
> - M=15887: 0.71% of outputs, rows 0..112;
> - M=16200: 0.35%, rows 312..368;
> - M=16300: 0.52%, rows 412..496.
>
> M=15800, M=16000 and M=16384 are correct. In the bpreshuffle tuner every `ck` instance fails at M=16200/16300 (errRatio 0.996 or launch failure), while all `cktile` instances and the FlyDSL non-8wave kernels are correct.
>
> **Expected:** either correct results (64-bit offsets, or split the launch along M) or an explicit error, as the FlyDSL 8-wave path already does (`overflows 32-bit buffer indexing`).
>
> **Related:**
> 1. `getPaddedM(M, N, K, gl=1)` returns 8192 for every M > 8192. A tuned M=8192 row is therefore applied to M up to 16384, where a kernel valid at 8192 (e.g. FlyDSL 8-wave for N=67584) can raise. Consider capping the padded lookup so it never maps to a smaller M, or checking the selected kernel's shape guard and falling back.
> 2. The tuner's default `errRatio` gate (0.05) would accept a kernel that corrupts < 5% of outputs. It did not matter here (0.996), but row-level corruption at 0.3-0.7% would pass.

## Upstream

- Tracker row 21: the aiter issue above.
- The v3_1 rows go with tracker row 8.
