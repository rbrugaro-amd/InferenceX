# Kimi-K3.1-Pro FP4 P/D on MI355X with ATOM

Reproducible stack for the ATOM P/D AgentX submission. One image serves every role and layout; behaviour
differences are env flags set by the recipe.

| layout | GPUs | target | recipe |
|---|---|---|---|
| 1P TP8/DCP8 + 2D TP8/DCP8 | 24 | vLLM C=64 point (InferenceX result 448908) | `recipes/tp8dcp8-1p2d-c64/` |
| 2 x PP8xTP1 prefill + ADP16/EP16 decode | 32 | C=256-264; best C=264: 28,095 tok/s/GPU, P90 43.14 | `recipes/pp8-adp16ep16/` (README: image digest, weights, launch) |

## Layout

```
image/
  Dockerfile          FROM rocm/atom-dev nightly, pinned by digest
  patches/atom/       git format-patch output, applied in file order
  patches/aiter/
  patches/mooncake/
  PATCHES.md          one row per patch: purpose, layout, env gate, upstream status, measured effect
  build.sh            build, label with provenance, push
tuned/                tuned GEMM/MoE tables copied into the image
recipes/<layout>/     override, env, README with the exact launch commands
bench/                analysis and microbenchmark tools
notes/                analysis notes
RUNS.md               run ledger
```

## Patch workflow

The source of truth for patches is a branch per repository on the forks (`rbrugaro-amd/ATOM`,
`rbrugaro-amd/aiter`), named `infx/v2/<topic>`, based on the exact commit the base image ships.
`patches/*/` is regenerated from those branches with `git format-patch <image_commit>..<branch>`; never edit
the patch files by hand. Moving to a newer nightly is a rebase of the branch onto the new image commit followed
by a re-export, a GSM8K/acceptance gate, and a perf check against the last ledger entry.

Before adding a patch, search upstream (merged commits and open PRs) for the same change; prefer porting an
upstream PR and cite it in `PATCHES.md`.

## Images

Built images are pushed to `rocm/mlperf-inference:<tag>`; `RUNS.md` records the image digest of every run.
