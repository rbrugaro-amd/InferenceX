# 1P TP8/DCP8 + 2D TP8/DCP8, C=64 (24 GPUs)

The serving config is the InferenceX recipe point `override_1p2d_tp8dcp8_c64` in
`inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/atom/mi355x-fp4/agentx/disagg-variants.yaml`, bound
by `kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg` in `inferencex-e2e/configs/amd-master.yaml` (image, model,
search-space point). Everything the engine needs is in the image; nothing is mounted except weights, logs and scratch.

## Image

`rocm/mlperf-inference:infx-k31-atom-nightly_202612131458-rocm10.0-<rev>`, built by `image/build.sh` from
`image/Dockerfile` + `image/patches/` + `tuned/` (see `image/PATCHES.md`). `<rev>` is the last commit that changed
any of those inputs. Pull it, or rebuild it anywhere with Docker and network access:

```bash
cd experimental/k31-atom/image && ./build.sh false      # true also pushes (needs a token with push access)
```

## Run on a new cluster (Spur driver, any Slurm + Docker cluster)

1. Copy `driver/sites/spur.env` to `driver/sites/<cluster>.env` and set: workspace paths, `MODEL_PATH`/`MODEL_MAP`
   (Kimi-K3.1-Pro and Kimi-K3.1-Pro-DSpark weights), `GSM8K_DIR`, `NIC`, ports, `NODE_SCRATCH`, `DATA_MOUNTS`, and
   `SITE_DOCKER_ARGS` (host RDMA provider library mounts if the image's libionic does not match the host driver).
2. Start one runner per node (`driver/start_runner.sh <jobid> <role>` uses `spur exec`; on plain Slurm run
   `driver/runner.sh <runner_dir> <role>` inside `srun --jobid <id> --overlap`).
3. Gate (real acceptance, GSM8K-400 >= 0.95, servers left up), then the scored hour (golden acceptance):

```bash
export SITE_ENV=$PWD/experimental/k31-atom/driver/sites/<cluster>.env
export IMAGE=<image> CONFIG_KEY=kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg SRT_RECIPE=override_1p2d_tp8dcp8_c64 \
  LOCAL_OVERRIDE=none PREFILL="p0:<ip>" DECODE="d0:<ip> d1:<ip>" PREWARM=1 STAGGER_S=30 GSM8K_MIN=0.95 PREFILL_GATE=1
SYNTHETIC_AL=off GSM8K_N=400 CLIENT=0 bash experimental/k31-atom/driver/launch.sh tp8dcp8-c64-gate
bash experimental/k31-atom/driver/stop.sh <gate run dir>
SYNTHETIC_AL=golden GSM8K_N=0 CLIENT=1 bash experimental/k31-atom/driver/launch.sh tp8dcp8-c64-1h
```

Results: `<run>/results/*_conc64.json` (`request_metrics.throughput.per_gpu.total_tput_tps`,
`request_metrics.latency.intvty.p90`). Record each scored run in `RUNS.md`.

## Local overrides in this folder

Experiment overrides used on the way (`bundle*.yaml`, `scratch-headroom.yaml`, `patches/*.py` per-node A/B plan
patches passed as `PLAN_PATCH`). The recipe point already contains the bundle3 settings plus the 0.95 / 2 GiB memory
reserve; use `LOCAL_OVERRIDE=none` to run it.

## Best results and how to reproduce them (image `...-04f5ac13c`)

Scored hours on Spur (24 x MI355X), all with the base recipe point plus one overlay from this folder. The rendered
server plans of these runs were re-rendered from this branch on 2026-12-18: identical except the weight paths.

| overlay (`LOCAL_OVERRIDE=`) | tok/s/GPU | P90 intvty | TTFT mean | run |
|---|---:|---:|---:|---|
| `torchcap-ef.yaml` (torch-allocator cap 4 GiB + decode MoE experts-first) | **15,348** | 98.69 | 3.09 s | 20261216T1826Z |
| `torchcap-ef-mns16.yaml` (+ decode max-num-seqs 16, vLLM's value) | 15,079 | 102.52 | 3.62 s | 20261216T2124Z |
| `torchcap-ef-mns16-rr.yaml` (+ decode round_robin, prefill budget 18432) | 15,009 | **102.86** | 3.84 s | 20261216T2359Z |
| vLLM reference (Spur repro) | 15,697 | 102.89 | 2.63 s | v1 20261211T0214Z |

Run the scored hour as above with `LOCAL_OVERRIDE=$PWD/experimental/k31-atom/recipes/tp8dcp8-1p2d-c64/<overlay>` and
`IMAGE=rocm/mlperf-inference:infx-k31-atom-nightly_202612131458-rocm10.0-04f5ac13c`. Client: `agentx-harness==1.0.14`
(`inferencex-e2e/infx/bench/agentic/requirements.txt`), dataset `semianalysisai/cc-traces-weka-062126` snapshot
`23f152f6f0f9399a85901b89a6458def0ef16729`.

Weights (what the site env's `MODEL_PATH` / `MODEL_MAP` must point at):

- Target: `moonshotai/Kimi-K3.1-Pro`. Revisions d9e99b07 / 80aff651 / c51ef076 differ only in `encoding_k3.py`; the
  runs above used a local copy that is gone; 80aff651's encoder is the likely match (`models/Kimi-K3.1-Pro-80aff651`
  in the Spur workspace = HF-cache weights + that encoder).
- Drafter: `Inferact/Kimi-K3.1-Pro-DSpark` main (50f5a10c, sliding-window drafter, `model.safetensors` sha256
  83a4f35d...). NOT `Inferact/Kimi-K3.1-Pro-DSpark-preview` (full-attention, paged draft KV): with it the P/D prefill's
  prefix reuse collapses (prompt tokens cached at first prefill schedule ~7 % instead of ~70-80 %).
