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
