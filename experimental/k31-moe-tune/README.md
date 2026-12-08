# Kimi-K3.1-Pro prefill: tune aiter's MXFP4 fused-MoE configs on one MI355X node

The Kimi-K3.1-Pro prefill (ATOM, PP8 x TP1, so no expert parallelism) runs its routed MoE through aiter's FlyDSL
MXFP4 "MXMOE" kernels with no tuned row for this shape: every token bucket uses aiter's heuristic fallback
(`no tuned FlyDSL config ... using heuristic MXMOE fallback`). At a full 8192-token prefill chunk one MoE layer takes
about 2.66 ms (stage 1) + 1.44 ms (stage 2), roughly twice the time needed to read the layer's expert weights.
This directory tunes that shape with aiter's own tuner so the result can be mounted into the serving image.

## What you need
- One node with 8 x MI355X (gfx950), Docker, internet access (Docker Hub and github.com/ROCm/aiter).
- About 1-2 hours. The 8192 bucket matters most (every full prefill chunk maps to it); the others are extras.

## Software (must match the serving image)
| item | value |
|---|---|
| image | `rocm/atom-dev:nightly_202611271632` (public; the serving image's base) |
| ROCm / torch | 7.2.4 / 2.10.0+rocm7.2.4 |
| FlyDSL | 0.5.3 |
| aiter | `0f8e5c18dcb5c95f5ea9078fa1f47feeff6293b0` + ROCm/aiter#8297 (`81e98d7a3`, re-base MXFP4 expert weights past 4 GiB) |

`tune.sh` checks out that aiter commit inside the container (in `/app/aiter-test`) and cherry-picks #8297 without
committing. The serving image carries an equivalent 4 GiB fix; kernel code can differ slightly, so the tuned rows are
re-timed on the serving image before use. If `env.txt` shows a FlyDSL or torch version other than the table above,
note it in your commit message.

## Shape
`untuned_k31_tp1_a4w4_fmoe.csv`: tokens 8192, 4096, 16384, 2048; model_dim 3584, inter_dim 3072, 896 experts, top-16,
SiTUv2 activation, bf16 in, MXFP4 activations and weights (per_1x32), gate/up kept separate (use_g1u1=1).
The tuner runs with the serving env `AITER_SITUV2_A4W4=1 AITER_FLYDSL_STAGE2_FP8=1` (set by `tune.sh`).
`val_shapes.csv` holds real chunk sizes (8139, 8192, 3500, 12000, ...) for timing the result; aiter rounds them up to
the bucket the way serving does.

## Run
```bash
git clone -b rbrugaro/k31-moe-tune-offsite <this repo> && cd InferenceX/experimental/k31-moe-tune
mkdir -p out && bash tune.sh 2>&1 | tee out/run.log         # SHAPES=... to override the shape file, IMG=... the image
```
Steps: pull the image; check out aiter; save `env.txt` and `tune_help.txt`; time the untuned fallback
(`baseline_run_config.log`); tune each bucket separately with the staged search (`--mxfp4-flydsl --mp 8`, not
`--fast-scan`, see ROCm/aiter#9427), writing `tuned_b<tokens>.csv` per bucket (this aiter's MXFP4 tuner does not
write the `-o2` profile file; the candidates' timings are in `tune_b<tokens>.log`); merge into
`kimik31_tp1_a4w4_tuned_fmoe.csv`; time the merged rows (`tuned_run_config.log`).

The 2026-12-08 run, the ROCm/aiter#8641 port (`patches/`) and its measurements are in [RESULTS.md](RESULTS.md).

If the tuner's CLI in `out/tune_help.txt` differs from the flags in `tune.sh`, adjust them; the important parts are
the staged search over the MXFP4 FlyDSL space and an error check (`--errRatio 0.05`).

## Success criterion
The 8192 row should beat the fallback (about 4.1 ms for both stages per call at 8192 tokens) by at least 10% and pass
the error check. Report any bucket that does not.

## Commit back to this branch
Commit everything under `out/`:
- `kimik31_tp1_a4w4_tuned_fmoe.csv` (the deliverable), `tuned_b*.csv`
- `baseline_run_config.log`, `tuned_run_config.log`, `tune_b*.log`, `status.txt`, `run.log`
- `env.txt`, `aiter_checkout.txt`, `tune_help.txt`

with a commit message giving the node type, the per-bucket before/after times and any deviation from the table above.
Do not commit anything else from the machine.
