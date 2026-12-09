# K3.1 prefill KDA kernels (P2), 2026-12-09: conv1d, k1_prepare, k2

Scope from `KERNEL_WORK_SCOPE_2026-12-08.md` P2, against the prefill profile (`PROFILE_K31_PD_C64_2026-12-08.md`).

| kernel | share of prefill GPU time | median per call |
|---|---|---|
| `_causal_conv1d_fwd_kernel` | 2.3% | 587 us |
| `k2_c_gluon` | 1.5% | 371 us |
| `k1_prepare_gluon` | 1.1% | 290 us |

Shape: the K3.1 TP1 KDA mixer.
- 96 heads × 128, so q/k/v are 12288 wide each.
- The conv reads 36864 channels as a strided slice of the fused `in_proj` output (row stride 49152), width 4.
- Prefill chunks of 8K tokens.

All runs: node 040, serving image `infx-k31-atom-prefill:main-pp` (aiter 0f8e5c18d).
- conv1d comes from the ATOM prefill tree, `atom/model_ops/mamba_ops/causal_conv1d.py` at
  `infx/k31-dspark-ep-prefill-sched` 837d73994.
- k1/k2 come from aiter `chunk_kimi_delta_attn`, `flash_kda` gluon path, with ATOM's flags
  (`safe_gate` with a gate lower bound, qk l2norm, gate and beta sigmoid in kernel, V-first state).

Scripts: `scratch/upstream/moe-onepass/work/kda/`; logs in `work/out/kda_*`.

## Answer

- **conv1d: −24% from a launch tile, same bits.**
  - The kernel is launched with a fixed 8-token × 256-channel tile and reaches ~2.0 TB/s.
  - `BLOCK_M=32, BLOCK_N=512` gives 598 → 453 us at 8192 tokens and 1050 → 822 us at 16384, about −0.14 ms per KDA
    layer.
  - Outputs and conv states are bit-identical for every tile tried (14 tiles; 1×8192, 4×2048, 1×16384 tokens; with
    initial states).
  - Committed, flag-gated (`ATOM_CAUSAL_CONV1D_TILE=32x512`, default unchanged), with a GPU test:
    ATOM branch `infx/k31-kda-conv1d-tiles` `f33686fe1` (worktree `scratch/upstream/moe-onepass/atom-kda`).
  - Expected effect: ~0.55% of prefill GPU time (−24% of a 2.3% kernel).
- **k1_prepare / k2_c: nothing to gain from knobs.**
  - The published gfx950 gluon schedules (`configs/gfx950/gluon/attention/chunk_delta_attn/DEFAULT.json`) are already
    the best of 10 alternatives (k1 `waves_per_eu` 0/2/4; k2_c BW 32/128 and 2/8 warps, `waves_per_eu`; k2_ab wide
    BW 128). All variants are within 1% or slower, with bit-identical output.
  - Splitting the walk into segments (`CHUNK_DELTA_ATTN_FLASH_KDA_SEG` = 16-128 chunks) is 25-33% slower: aiter's
    heuristic (no segments at H=96) is right.
- **Folding conv1d into k1_prepare would remove most of the conv kernel.** Estimate: −0.3 ms per KDA layer,
  ~−1.3% of prefill GPU time. It needs an aiter gluon kernel change plus ATOM conv-state handling: days, not done.
  See "Fold".

## 1. conv1d (`_causal_conv1d_fwd_kernel`)

Counters at 8192 tokens, one call:

| tile | us | past-L2 reads (128 B) | writes | waves | SQ_WAIT_INST_ANY / WAVE_CYCLES |
|---|---|---|---|---|---|
| 8×256 (default) | 601 | 6.51M (0.83 GB) | 9.44M (q,k,v 0.6 GB) | 590K | 20% |
| 32×512 | 451 | 5.18M (0.66 GB) | 9.44M | 74K | 46% |

- Data: x is 8192 × 36864 bf16 = 0.6 GB, and q/k/v together are another 0.6 GB.
- The default tile over-reads 38%. Each 8-token program re-reads a 3-token halo, the strided rows waste part of each
  line, and 590K tiny waves add launch overhead.
- Bigger M tiles cut both.
- Even 32×512 sits at ~2.7 TB/s, so the remaining gap to HBM is the read pattern: 36864 of every 49152 channels,
  plus the halo.

Sweep (us; 1×8192 / 4×2048 / 1×16384 tokens; every row has the same md5 as the default):

| BLOCK_M × BLOCK_N, warps | 1×8192 | 4×2048 | 1×16384 |
|---|---|---|---|
| 8×256, 4 (default) | 598 | 598 | 1050 |
| 8×256, 8 | 1007 | 1007 | 1971 |
| 16×256, 4 | 550 | 553 | 1043 |
| 32×256 / 64×256, 4 | 531 / 527 | | |
| 8×512 / 8×1024, 4 | 485 / 487 | 487 / 480 | 886 / 879 |
| 16×512 / 16×1024, 4 | 456 / 459 | 461 / | |
| **32×512, 4** | **453** | **451** | **822** |
| 32×128 / 64×128 / 128×128, 4 | 882 / 871 / 866 | | |
| 32×512, 8 / 32×1024, 4 | 539 / | | |

Notes on the sweep:
- 8 warps is always worse.
- `num_stages` 1/2/3 changes nothing.

### The change (ATOM `infx/k31-kda-conv1d-tiles` f33686fe1, on 837d73994)
- `ATOM_CAUSAL_CONV1D_TILE="<BLOCK_M>x<BLOCK_N>"` sets the tile in `atom/utils/envs.py`. `""` keeps 8x256.
- `prefill_tile()` sets the kernel and its program map (`compute_causal_conv1d_metadata`) together. A precomputed
  map for another BLOCK_M is rebuilt.
- A requested tile must divide the q/k/v widths and the APC block size, else it raises a clear error.
- Test `tests/model_ops/test_causal_conv1d_tile_gpu.py`, 10 cases:
  - bitwise vs default for 5 tiles over a varlen batch with mixed initial states;
  - a map built for the default tile;
  - bad specs.
  It passes with and without the env set. The existing `test_causal_conv1d_metadata_gpu.py` gives the same result as
  before (`test_conv_matches_without_metadata` fails 4 cases on the unmodified file too: it uses k_dim 128 with
  BLOCK_N 256).
- To use in serving: set `ATOM_CAUSAL_CONV1D_TILE=32x512` in the prefill env. This needs the commit in the prefill
  tree; the overlay is not built yet.
  - The serving ATOM is the endpoints series. Apply this one-file diff (`causal_conv1d.py`) plus the `envs.py` line to
    the prefill overlay's copies.
  - For K3.1 TP1, 12288 is divisible by 512. For TP8 (1536) also.
  - APC/prefix-cache block size must be a multiple of 32.

## 2. k1_prepare_gluon / k2_c_gluon (aiter `flash_kda`)

At 8192 tokens, one sequence with an initial state: k1 291-301 us, k2_c 372-379 us, total 675-692 us. This matches
production (290 / 371).

Counters (one call):

| kernel | us | waves | past-L2 reads | writes (64 B) | MFMA busy | waits |
|---|---|---|---|---|---|---|
| k1_prepare (8192) | 258 | 49K | 4.7M | 12.8M (0.82 GB: w, u, A for k2) | 2.1e8 SIMD-cycles (~42%) | 48% |
| k2_c (8192) | 669 (profiled) | **768** | 14.5M | 6.6M | 1.8e8 | 11% |

- **k2_c** runs 96 heads × 2 column blocks = 192 workgroups, a serial walk over 256 chunks each, on 256 CUs. It is
  bound by that serial recurrence. More parallelism would come from segmenting the walk, but measured that costs more
  (pass A + scan) than it saves.
- **k1** has about the MFMA/wait profile of the MoE GEMMs: latency-bound, no published knob moves it.

Schedule sweep (k1 + k2_c, us at 8192):

| variant | k1 | k2_c | total |
|---|---|---|---|
| published (k1 2 warps wpe 3; k2_c BW 64, 4 warps) | 301 | 379 | 692 |
| k1 wpe 0 / 2 / 4 | 341 / 336 / 439 | | 716 / 708 / 817 |
| k2_c BW 32, 2 warps | | 502 | 807 |
| k2_c BW 128, 4 / 8 warps | | 466 / 458 | 751 / 757 |
| k2_c BW 64, 8 warps | | 500 | 815 |
| k2_c wpe 2 / k2_ab wide BW 128 | | 373 / 375 | 685 / 684 |
| segmented, 128 / 64 / 32 / 16 chunks | | | 873 / 853 / 843 / 900 |

16384 tokens shows the same ordering.

## 3. Fold conv1d into k1_prepare (assessment, not built)

Today conv1d writes q, k and v (0.6 GB at 8K tokens) and k1/k2 read them back. If k1 read the raw `in_proj` slice and
applied the width-4 conv (+ SiLU) per chunk itself, with a 3-row halo from the previous chunk, and wrote only what k2
needs:
- the conv kernel (453 us after the tile change) and one 0.6 GB write+read pass go away;
- k1's own reads stay about the same (x for q, k, v instead of q, k, v);
- k1 also writes q for k2, and conv state.

**Estimate:** −0.3 ms per KDA layer (−0.45 conv, +~0.1-0.15 in k1), ~1.3% of prefill GPU time. That assumes k1 stays
latency-bound and absorbs the extra elementwise work.

**What it needs:**
- an aiter `flash_kda` K1 variant with an `x` input and conv weight/state arguments (varlen, initial conv state from
  `conv_states[cache_indices_in]`, final conv state written to `cache_indices`);
- the matching ATOM call site in the KDA mixer, including the state-checkpoint path that reads `conv_state_len`;
- a bitwise test against conv1d + K1.

Days of work, upstream in aiter. It is the next step if KDA prefill is pursued.

## 4. Tracker

- Row: conv1d tile flag (ATOM, PR-ready, small).
- k1/k2: no change.
- Fold: recorded as a next step.
