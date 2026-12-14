# Run ledger

One row per scored run. Run data lives in `/shared_nfs/rbrugaro/infx_k31_atom_v2/runs/<run_id>/` (cluster local);
the row must be enough to rerun it elsewhere: image digest + recipe path at a commit of this branch.

Chart axes: P90 interactivity (1 / P90 ITL, TTFT excluded) and total (input+output) tok/s per GPU
(`throughput.per_gpu.total_tput_tps`). Gaps are quoted against the Spur repro (like-for-like) and the published point.

| run_id | date | layout | C | image digest | recipe @ commit | changes vs previous | out tok/s | total tok/s/GPU | p90 intvty | TTFT mean | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ref vLLM 448908 | 2026-12 | 1P2D TP8/DCP8 | 64 | vllm/vllm-openai-rocm:kimi-k31-278c367 | upstream | published | 2,740 | 15,838 | 104.5 | | target |
| 20261211T0214Z_k31-vllm-c64-repro (v1 ws) | 2026-12-11 | 1P2D TP8/DCP8 | 64 | same | v1 kit | Spur repro | 2,701 | 15,697 | 102.88 | 2.63 s | baseline on Spur |
| 20261213T0013Z_k31-tp8dcp8-c64-r13h-1h (v1 ws) | 2026-12-13 | 1P2D TP8/DCP8 | 64 | rocm/atom-dev:nightly_202612041506 + mounts | v1 | best v1 ATOM | 2,421 | 13,816 | 90.05 | 4.03 s | v1 best: y -12.0% / x -12.5% vs repro; -12.8% / -13.8% vs published |
| 20261214T0713Z_v2-tp8dcp8-c64-gate | 2026-12-14 | 1P2D TP8/DCP8 | - | rocm/mlperf-inference:infx-k31-atom-nightly_202612131458-rocm10.0-24ef11d78 (per-node builds) | override_1p2d_tp8dcp8_c64 @ 24ef11d78 | v2 image, R13h config, real AL gate | - | - | - | - | PASS: GSM8K 0.9975, prefill probe, AL 4.30 tok/fwd |
| 20261214T0737Z_v2-tp8dcp8-c64-base-1h | 2026-12-14 | 1P2D TP8/DCP8 | 64 | same | same @ 386c425d7 | v2 baseline | - | - | - | - | FAILED min 17 of warm-up: prefill rank 3 HSA_STATUS_ERROR_OUT_OF_RESOURCES after a GPU hang dump on a scratch-spilling kernel (FlyDSL MoE JIT-built at launch, no tuned row); prefill gpu-mem 0.95 |
| 20261214T0814Z_v2-b1-sanity-1p1d | 2026-12-14 | 1P1D TP8/DCP8 | 32 | ...-3e39acc89 (sha256:f178b0d4) | bundle1-sanity-1p1d.yaml @ e7ad4b874 | bundle1 prefill flags + prefill gpu-mem 0.92, real AL, 15 min | 864 | 7,437 | 59.4 | 6.43 s | sanity PASS (GSM8K 0.990, no HSA error in 25 min, early T0 on ~all handoffs, 800 superseded state images); real agentic AL is 2.34 tok/fwd vs golden 3.36, so not comparable to scored runs |
| 20261214T0851Z_v2-b1-c64-1h | 2026-12-14 | 1P2D TP8/DCP8 | 64 | ...-3e39acc89 (sha256:f178b0d4) | bundle1.yaml + patches/decode1_no_hipq.py @ e7ad4b874 | bundle1 prefill (early T0 handoff+register, state supersede, state 24 GiB, tier demand, LMCache 112 GiB, gpu-mem 0.92); decode1 without #2604/HW queues | 2,423 | 14,007 | 88.27 | 4.25 s | y -10.8% / x -14.2% vs repro (+1.4% / -2.0% vs R13h). Early T0 on all handoffs; TTFT not improved. decode0 = decode1 per batch size (stream config irrelevant on ROCm 10); v2 decode ~2-3% slower per request than R13h at B=18 |
| 20261214T1023Z_v2-b2-check | 2026-12-14 | 1P2D TP8/DCP8 | 64 | ...-27fd3c7d9 | bundle2-check.yaml + patches/decode1_no_b2.py @ 49f371870 | decode0 with FlyDSL sparse MLA (fp8pv) + FP8 AttnRes input; decode1 without; real AL, 20 min | - | - | - | - | check PASS: GSM8K 0.9925, both kernels active, no fallback; decode0 vs decode1 per-step equal within noise (~40 ms at B=18, real AL 2.24/2.29) -> kernels left out of bundle3 |
| 20261214T1113Z_v2-b3-c64-1h | 2026-12-14 | 1P2D TP8/DCP8 | 64 | ...-5403df4c1 (sha256:b2257696) | bundle3-nokernels.yaml @ 5403df4c1 | bundle1 + decode-policy power_of_two + OFFLOAD_STATE_SUPERSEDE_LAG=1, state 40 GiB (no decode kernels); prefill started 25 min late (VRAM still held at prep) | 2,488 | 14,389 | 88.43 | 3.21 s (p90 7.26) | **best v2**: y -8.3% / x -14.0% vs repro (+4.1% / -1.8% vs R13h). Routing balanced the decodes (mean running 13.0 / 12.4); x gap is decode step time |
