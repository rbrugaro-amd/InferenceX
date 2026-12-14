# Draft aiter issue (tracker row 21, P7). Do not file without the user's OK.

Repo: ROCm/aiter. Suggested labels: bug, CK.

---

**Title:** gemm_a8w8_bpreshuffle: the untuned default (CK) writes wrong output rows without an error when the padded C is >= 2 GiB (e.g. N=67584, K=7168, M=16200)

**Environment**
- MI355X (gfx950, 256 CUs), ROCm 7.2.
- aiter main 6b029d131 (`gemm_op_a8w8.py` and `tuned_gemm.py` unchanged since e62e1a7e3, which is the aiter in
  `rocm/atom-dev:nightly_202612071510`, where this was re-run). First seen on aiter 0f8e5c18d.
- Shape: Kimi-K3.1 dense-layer gate_up at TP1, N=67584, K=7168. FP8 per-token activations, per-channel FP8 weights
  `shuffle_weight(layout=(16, 16))`, bf16 output. 16K-token prefill chunks reach M > 15872.

**Repro** (attached `issue_repro.py`, about 30 lines, 1 GPU):

```python
out = aiter.gemm_a8w8_bpreshuffle(xq, w_shuffled, x_scale, w_scale, None, dtypes.bf16)  # no tuned row for this shape
```

With no tuned row, `_gemm_a8w8_bpreshuffle_into` falls through to `gemm_a8w8_bpreshuffle_ck`. That runs the CK heuristic
kernel `kernel_gemm_xdl_cshuffle_v3_multi_d_b_preshuffle_2lds<..., GemmSpecialization 7 (MNKPadding), 256 threads,
128x128x128, ..., BlockGemmPipelineVersion 2>`. An aligned M gets the same tile with GemmSpecialization 0. Results,
where "bad" means more than 5% off an fp32 reference:

| M | M % 128 | ceil(M/128)·128·N·2 bytes | bad outputs | bad rows |
|---|---|---|---|---|
| 15800 | 56 | 2.145e9 (< 2^31) | 0 | |
| 15872 / 16000 / 16384 | 0 | any | 0 | |
| 15887 | 15 | 2.163e9 | 0.71% | 113 whole rows, 0..112, max abs err 5.5 |
| 16200 | 72 | 2.197e9 | 0.35% | 57 rows, 312..368 |
| 16300 | 44 | 2.215e9 | 0.52% | 85 rows, 412..496 |

Re-run on 2026-12-09 against `rocm/atom-dev:nightly_202612071510` (aiter e62e1a7e3, the same `gemm_op_a8w8.py` as
main): the same rows are wrong at M=15887 / 16200 / 16300 (0.708% / 0.346% / 0.515% of the outputs; rows 0..112,
312..368, 412..496), and M=15800 / 15872 / 16000 / 16384 are correct. The FlyDSL 8-wave kernel raises from M=16000 up in
this run, and runs at 15887.

- No error or warning is raised.
- The wrong rows sit near the start of C. That looks like a signed 32-bit wrap of a padded-tile store or epilogue offset.
- It is the whole CK v3 bpreshuffle family, not only the heuristic pick. In `gemm_a8w8_bpreshuffle_tune.py` at
  M=16200/16300, every `ck` instance (159) fails: 149 with errRatio 0.996 and 10 at launch. All 259 `cktile` instances
  and the FlyDSL non-8-wave kernels are correct there.

**Expected.** Either a correct result or an explicit error. The FlyDSL 8-wave path already raises (`[FlyDSL 8wave] M=...
N=67584 K=7168 overflows 32-bit buffer indexing`). `gemm_op_a8w8._ck_bpreshuffle_output_fits` already describes the CK
limit ("writes wrong rows without error from 2 GiB") and keeps the tuned-FlyDSL fallback off CK past it. The untuned
default path does not check it.

**Possible fixes** (all measured at M=16200 on MI355X; the default CK takes 7985 us there):
1. In the default path, when `not _ck_bpreshuffle_output_fits(m, n, Y.element_size())`, run CK on row slices that each
   fit, writing into `Y` (`gemm_a8w8_bpreshuffle_out` on row views): correct, 7703 us.
2. Route those shapes to the `cktile` default: correct; best instance 6712 us.
3. Route them to a FlyDSL non-8-wave kernel, for example `flydsl_bpreshuflle_160x192x128_F8_F8_B16_1x1x4x2_default`:
   correct at every M tested (15800..16384), 6087 us.
4. Or at least raise, as the 8-wave path does.

**Related, smaller points**
1. `get_padded_m(M, N, K, gl=1)` returns 8192 for every M > 8192 at this N. A tuned M=8192 row therefore serves M up to
   16384, and a kernel valid at 8192 can raise above it (the 8-wave kernels at M >= 15888 here). The comment in
   `gemm_a8w8_bpreshuffle_flydsl` notes this for the non-8-wave launcher (`PRESHUFFLE_M_MAX`). The 8-wave path has no
   such fallback: it raises.
2. The tuner's default `errRatio` gate (0.05) would accept a kernel that corrupts fewer than 5% of the outputs. That did
   not matter here (0.996), but whole-row corruption at 0.3-0.7% of the outputs would pass it.

Workaround we use: tuned FlyDSL 160x192 rows for 67584x7168 at the gl0 keys 16000/16128/16256/16384, in our Kimi-K3.1
config PR (branch `upstream/aiter-k31-tuned-gemm`).

---

Internal: repro `src/gemm-k31-prefill/p7/issue_repro.py` (+ `repro.log` on aiter 0f8e5c18d, `profile_p7.csv` tuner sweep);
re-run on main's image: `scratch/upstream/tools/logs/p7_main.log`. Notes: `notes/G9_PREFILL_GEMM_TUNE_2026-12-08.md` (P7).
