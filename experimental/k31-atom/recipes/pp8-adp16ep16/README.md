# 2 x PP8 prefill + 1 x DP16/EP16 decode, C=256-264 (32 GPUs)

Four nodes, eight MI355X each:

| role | nodes | parallelism | notes |
|---|---|---|---|
| prefill0, prefill1 | 1 each | PP8 x TP1 (eager), LMCache CPU tier 96 GiB + 16 GiB state per rank | prefill0 also runs the router (atomesh) and the AgentX client |
| decode0 + decode1 | 2, one engine | DP16 attention / EP16 MoE (MegaMoEInternode across the two nodes), DSpark MTP 4 | decode0 runs the API server and DP coordinator |

The serving config is the InferenceX recipe point `override_2p1d_dp16_c48` in
`inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/atom/mi355x-fp4/agentx/disagg-variants.yaml`, bound
by `kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg` in `inferencex-e2e/configs/amd-master.yaml`, plus one overlay
from this folder (`LOCAL_OVERRIDE`). The best point's overlay is `ep-2p8-1d16-c264-dq200-cg-mv8.yaml`.

## Best results (Spur, image `...-04f5ac13c`)

All scored hours (3600 s, golden acceptance, `agentx-harness==1.0.14`), 0 errors. Each row changes one thing from
the row above it.

| overlay | change | tok/s/GPU | P90 intvty | TTFT mean | run |
|---|---|---:|---:|---:|---|
| `ep-2p8-1d16-c256.yaml` | C=256 base | 25,201 | 42.76 | 9.19 s | 20261218T2235Z |
| `ep-2p8-1d16-c256-dq.yaml` | decode `ATOM_PREFILL_DELAYER_MAX_QUEUE_MS=500` | 27,028 | 42.54 | 5.96 s | 20261219T0201Z |
| `ep-2p8-1d16-c264-dq-cg.yaml` | C=264, decode graphs 12/20 | 27,508 | 42.81 | 6.85 s | 20261221T1957Z (JSON rebuilt, see below) |
| `ep-2p8-1d16-c264-dq-cg-mv16.yaml` | decode `--dp-session-move-margin 16` | 27,978 | 43.07 | 6.52 s | 20261221T2200Z |
| `ep-2p8-1d16-c264-dq200-cg-mv16.yaml` | queue-age bound 200 ms | 28,100 | 43.00 | 6.51 s | 20261221T2335Z |
| **`ep-2p8-1d16-c264-dq200-cg-mv8.yaml`** | session-move margin 8 | **28,095** | **43.14** | **6.37 s** | **20261222T0108Z** |

The best run's rendered server plan was re-rendered from this branch on 2026-12-22 with the same node IPs: 534 keys,
0 differences. Analysis: `notes/C256_ANALYSIS_2026-12-18.md`, `notes/PLAN_ALLOC_2026-12-21.md`; ledger: `RUNS.md`.

## What you need

### Image

`rocm/mlperf-inference:infx-k31-atom-nightly_202612131458-rocm10.0-04f5ac13c`, OCI index digest
`sha256:3b3d13714c1912f50cd0da13702e1bceace80efefca456cddaf42bcfb0fbe994` (linux/amd64 manifest
`sha256:b83fd6dcf1ab30cf986d75c6d3f38e9593f39a9309c779a131c76f97f5f436de`, 13 GB). The repository is private: pull it
with an account that has access, or rebuild it from this branch (`image/` has not changed since `04f5ac13c`):

```bash
cd experimental/k31-atom/image && ./build.sh false      # true also pushes (needs a token with push access)
```

It carries every ATOM / aiter / Mooncake patch (`image/PATCHES.md`), the tuned GEMM/MoE tables (`tuned/`), atomesh
(router version `c7484314`) and `/opt/infx/lib/ringshim3.so`. One runtime fix is mounted, not baked in:
`driver/overlays/tp_multinode_storetimeout.py` over `/app/ATOM/atom/model_engine/tp_multinode.py` with
`ATOM_STORE_TIMEOUT_S=1800` (`driver/sites/spur_storetimeout.env`). Without it a decode node that loads weights
slowly makes the other node's ranks time out after torch's 300 s at the first MegaMoEInternode collective.

### Weights

- Target: `moonshotai/Kimi-K3.1-Pro` at revision `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. Revisions `d9e99b07`,
  `80aff651` and `c51ef076` differ only in `encoding_k3.py`; the runs used `d9e99b07`'s weights with `80aff651`'s
  encoder (git blob `2fb464acfeb914a058b6512cf1c471d65fb4610f`), which is exactly revision `80aff651`. The encoder
  matters: the 11-05 one breaks P/D prefix reuse.
- Drafter: `Inferact/Kimi-K3.1-Pro-DSpark` at `50f5a10c9385fb9a225c534dda8f7a1f5ae87110` (sliding-window drafter;
  `model.safetensors` sha256 `83a4f35d3a68fe69275b548a0658f687b5bddaf48f8201f999ef81b538f1fb5f`). **Not**
  `Inferact/Kimi-K3.1-Pro-DSpark-preview`: with it prefix reuse collapses (~7 % cached at first prefill schedule
  instead of ~93 %).

```bash
huggingface-cli download moonshotai/Kimi-K3.1-Pro --revision 80aff651e9b2d2f5b9f70f92a0a7a77054418e16 --local-dir <target>
huggingface-cli download Inferact/Kimi-K3.1-Pro-DSpark --revision 50f5a10c9385fb9a225c534dda8f7a1f5ae87110 --local-dir <drafter>
```

Point the site env's `MODEL_PATH` at `<target>` and its `MODEL_MAP` at both
(`moonshotai/Kimi-K3.1-Pro=<target> Inferact/Kimi-K3.1-Pro-DSpark=<drafter>`).

### Client and dataset

`agentx-harness==1.0.14` (`inferencex-e2e/infx/bench/agentic/requirements.txt`; `infx/bench/agentic/venv.py` builds
the venv in `$NODE_SCRATCH/agentx-runtime` when `arm.sh` starts the client), dataset `semianalysisai/cc-traces-weka-062126` snapshot
`23f152f6f0f9399a85901b89a6458def0ef16729`. The client runs on prefill0 against the router on `localhost:8000`.

### Nodes

- 8 x MI355X per node, RDMA between all four nodes (Mooncake KV transfer prefill -> decode, MegaMoEInternode between
  the two decode nodes).
- Prefill nodes: >= ~1 TB free host RAM (LMCache 96 GiB + state 16 GiB per rank x 8; `KV_OFFLOAD_DRAM_SIZE` 1792 GiB).
  Spur nodes have 2.75 TB.
- Node scratch (`NODE_SCRATCH`): client venv, aiperf temp files, MoRI JIT cache, traces.
- Prefer non-preemptible jobs for the prefills: prefill0 hosts the router and the client, so losing it loses the run.

## Settings that are specific to Spur

Copy `driver/sites/spur_storetimeout.env` (and `spur.env`, which it sources) to `driver/sites/<cluster>.env` and set:
workspace paths, `MODEL_PATH` / `MODEL_MAP`, `GSM8K_DIR`, `NIC`, `NODE_SCRATCH`, `DATA_MOUNTS`, `SITE_DOCKER_ARGS`
(Spur mounts the host `libionic` provider over the image's; keep the store-timeout mount).

The recipe also carries settings for Spur's AMD Pollara (`ionic`) NICs; on other NICs change them in an overlay:

| setting | Spur value | where |
|---|---|---|
| `ATOM_MOONCAKE_IB_DEVICE_FMT` | `ionic_{gpu}` | recipe base, both roles |
| `MORI_RDMA_DEVICES`, `NCCL_IB_HCA` | `ionic_0..7` | recipe base, decode |
| `MORI_DEVICE_NIC` | `ionic` | recipe base, decode |
| `MORI_IB_GID_INDEX`, `NCCL_IB_GID_INDEX`, `MC_GID_INDEX` | `1` | recipe base |
| `MORI_SOCKET_IFNAME` | `ens3` | overlay, decode |
| `HSA_USERPTR_FOR_PAGED_MEM=1` + `LD_PRELOAD=/opt/infx/lib/ringshim3.so`, `RINGSHIM_MODE=lib` | | overlay, decode: puts MegaMoEInternode's host rings in memory the ionic NIC can pin |
| `ATOM_NUMA_NODE` | `0,0,0,0,1,1,1,1` | recipe base, prefill (GPU -> NUMA map) |

## Run it

1. Start one runner per node: `driver/start_runner.sh <jobid> <name>` (uses `spur exec`; on plain Slurm run
   `driver/runner.sh <runner_dir> <name>` inside `srun --jobid <id> --overlap`). `<name>` is what `PREFILL` /
   `DECODE` below refer to.
2. On a new cluster or image, gate first: real acceptance, GSM8K, servers left up.
3. Scored hour.

```bash
export SITE_ENV=$PWD/experimental/k31-atom/driver/sites/<cluster>.env
export IMAGE=rocm/mlperf-inference:infx-k31-atom-nightly_202612131458-rocm10.0-04f5ac13c \
  CONFIG_KEY=kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg SRT_RECIPE=override_2p1d_dp16_c48 \
  LOCAL_OVERRIDE=$PWD/experimental/k31-atom/recipes/pp8-adp16ep16/ep-2p8-1d16-c264-dq200-cg-mv8.yaml \
  PREFILL="p0:<ip> p1:<ip>" DECODE="d0:<ip> d1:<ip>" STAGGER_S=30 GSM8K_MIN=0.95

# gate (optional on Spur with this image; do it elsewhere)
PREWARM=1 PREFILL_GATE=1 SYNTHETIC_AL=off GSM8K_N=400 CLIENT=0 bash experimental/k31-atom/driver/launch.sh c264-gate
bash experimental/k31-atom/driver/stop.sh <gate run dir>

# scored hour (warm-up ~15 min, then 60 min)
PREWARM=0 PREFILL_GATE=0 SYNTHETIC_AL=golden GSM8K_N=0 CLIENT=1 bash experimental/k31-atom/driver/launch.sh c264-1h
bash experimental/k31-atom/driver/stop.sh <run dir>      # after "client exit" in <run dir>/arm.log
```

Results: `<run>/results/*_conc264.json` (`request_metrics.throughput.per_gpu.total_tput_tps`,
`request_metrics.latency.intvty.p90`). Readout tools: `notes/c256/readout.py <run dir>` (chart numbers, 10-min
bins, per-engine server stats), `ttft_join.py`, `pipe_split.py`, `chunk_gaps.py`, `client_dd.py`.

## Known issues

- **Startup time:** 9-30 min. Cold page cache, the decode ranks read ~390 s of checkpoint each; one slow node is
  what the store-timeout fix covers. Warm (second run on the same nodes): ~9 min.
- **aiperf post-processing hang:** once in four completed C=264 hours the client finished every request but spun at 100 % CPU
  in "Processing records results" and wrote no summary JSON. The scored records are complete in
  `results/conc_*/aiperf_artifacts/profile_export.jsonl`; `notes/c264/reconstruct_result.py <run> <template json>
  --out <json>` rebuilds the result JSON (exact against the official C=256 file), and
  `launchers/client_watchdog.sh` (Spur workspace) stops the client after 10 min of post-processing so the next point
  can start.
- **Burst (preemptible) prefill jobs:** a preempted prefill kills the run (12-19: both lost 25 min in).
