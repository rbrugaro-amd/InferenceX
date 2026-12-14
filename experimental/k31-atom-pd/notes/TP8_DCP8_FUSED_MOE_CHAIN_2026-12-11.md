# TP8/DCP8 decode: vLLM's fused latent-MoE chain in ATOM (ATOM_K3_AKR_MOE), 2026-12-11

Goal: port vLLM's Kimi-K3.1 MoE decode chain (Inferact/amd-kernels, "kdamoe") into ATOM's production (mono-off)
TP8/DCP8 decode, behind a default-off flag, for the next P/D run (R10). Bar: a per-layer A/B win and GSM8K >= 0.98.

## Result

| | production MoE (r2c) | akr chain (r3-fmoe) |
|---|---|---|
| MoE block / layer, 80 rows | 267.3 us | 234.2 us |
| 100 rows | 291.7 us | 261.1 us |
| 120 rows | 304.1 us | 274.5 us |
| step B=4 / 8 / 12 | 23.64 / 28.25 / 31.95 ms | 22.68 / 27.17 / 30.58 ms |
| step B=16 | 37.17 ms | **34.13 ms (-3.04, -8.2%)** |
| step B=20 / 24 | 39.84 / 42.37 ms | 37.74 / 40.00 ms |
| GSM8K (n=400, real AL) | 0.9925 | 0.9900 |

Standalone TP8/DCP8 decode on node 177 (Mooncake consumer built, no transfers), mono OFF, AgentX-like 100-140K prompts
(aiperf coding corpus; notes/TP8_DCP8_MONO_K2_BANDWIDTH_2026-12-11.md describes the bench), client step time. Runs:
`runs/20261211T0446Z_fmoe-srv-monooff-base`, `runs/20261211T0514Z_fmoe-srv-monooff-akr2`. Per-layer numbers from the
B=16/20/24 profiler windows (`notes/tp8dcp8/fmoe/moe_blocks.py`; production anchored at topk_reg, the chain at the
fused router). R10 pre-flight with R9's decode flags: `runs/20261211T0538Z_fmoe-srv-r10check` (see below).

## R10 pre-flight (chain + R9's decode flags)

`runs/20261211T0538Z_fmoe-srv-r10check` (override `nightly-tp8dcp8-1p2d-c64-k2bench-r10check.yaml`): r3-fmoe tree,
ATOM_K3_AKR_MOE=1, ATOM_K3_MONO_DCP_PD_DECODE "0", AITER_TOPK_DECODE_LONG_ROW_SPLIT=1 on the decode aiter overlay
src/aiter-topk-longrow-ov (8cf76c697), amd_kernels mounted. Chain on (log line), no tracebacks; step B=16 34.48 ms,
B=24 40.16 ms (chain alone: 34.13 / 40.00); GSM8K 0.9950 (n=400).

## What the chain is

`atom/models/kimi_k3/akr_moe.py` (ATOM tree `src/atom-k31-tp8-decode-r3-fmoe`, branch `infx/k31-tp8dcp8-decode-r3-fmoe`
= r2c b1d00719d + 7aa3c617a module/flags/tests + bc37fea06 model wire-up), per layer:

1. router GEMM + sigmoid/bias top-16 + BM16 sort aux, one launch (`router_sigmoid_bias_topk`, `moe_sort_from_aux`);
2. latent down projection with the MXFP4 activation quant in its epilogue (`bf16_latent_down_mxfp4_quant`);
3. shared experts (ATOM's KimiMLP, TP partial) forked on the block's alt stream;
4. routed experts, stage 1 + act + stage 2 + slot sum, one entry (`mxfp4_moe_experts`);
5. join, then latent all-reduce + RMSNorm + this rank's 896-column up-projection shard added into the shared partial
   (`allreduce_latent_rmsnorm_up_proj`, an 8-rank spinning kernel: nothing may run beside it on another stream);
6. one all-reduce of [M, 7168] (ATOM's custom AR).

vs ATOM production: gate hgemm, latent down hgemm, topk_reg, two opus sorting launches, fused_mx_quant_moe_sort,
mfma_moe1, gemm2_a4w4, lamport AR, add_rmsnorm_quant, replicated [7168 x 3584] up_proj, plus the shared experts' own AR.

No weight copies: ATOM's Mxfp4MoEMethod preshuffle (moe_shuffle_weight / moe_shuffle_scale, no GU interleave) is
byte-identical to amd_kernels' `MoeWeights.from_checkpoint` layout (GPU test `test_atom_mxfp4_preshuffle_is_the_amd_kernels_layout`).
A layer an entry rejects keeps the production path, logged once. Log line when on: `Kimi-K3 akr MoE chain on (up to 192 rows)`.

Not ported (phase 2, optional): vLLM defers the final all-reduce into the next layer's fused AR + AttnRes + RMSNorm
(`norm/allreduce_attnres_rmsnorm_h7168_ranks8`); estimated ~3 us a layer here.

## Chain microbench (amd_kernels pieces, 8 ranks, CUDA graphs, 4 rotating layers of random weights)

`notes/tp8dcp8/fmoe/chain_bench.py` (`runs/20261211T053550Z_fmoe-chain-c2`), slowest rank, us a layer:

| rows | distinct experts | chain | router+sort | down+quant | experts | shared (alone) | latent tail | final AR |
|---|---|---|---|---|---|---|---|---|
| 16 | 113 | 107.1 | 11.8 | 12.8 | 45.3 | 25.4 | 14.6 | 9.5 |
| 40 | 229 | 153.6 | 13.2 | 14.1 | 84.1 | 29.9 | 16.2 | 11.1 |
| 60 | 319 | 189.5 | 13.7 | 15.0 | 110.3 | 30.8 | 17.5 | 12.9 |
| 80 | 395 | 227.6 | 14.7 | 17.3 | 129.1 | 32.5 | 18.2 | 16.2 |
| 100 | 453 | 247.9 | 15.5 | 18.3 | 154.1 | 36.7 | 20.5 | 17.4 |
| 120 | 502 | 266.8 | 15.8 | 19.7 | 171.5 | 34.8 | 20.6 | 16.9 |

(The served chain at 80 rows, 234.2 us, matches the microbench's 227.6.) Router: 9.9 us fused (13.3 with aux) vs 20.4
stock at 80 rows. Experts (cluster routing, 80 rows): 127.2 us vs 143.7 for aiter fused_moe. In the served trace the
experts kernel overlaps the shared FP8 GEMMs on the alt stream and the two contend; the experts are ~55% of the chain.

## Flags and launch (R10)

* `ATOM_K3_AKR_MOE=1` (default 0), `ATOM_K3_AKR_MOE_MAX_M` (default 192; rows a step may have to take the chain).
* `amd_kernels` must be importable in the decode container: Inferact/amd-kernels @ b0f594c cloned at `ext/amd-kernels`,
  mounted read-only: `-v $W/ext/amd-kernels/amd_kernels:/opt/venv/lib/python3.12/site-packages/amd_kernels:ro`. FlyDSL
  >= 0.5.5 (the nightly1204 image has 0.5.5). P/D: `NIGHTLY_DECODE_MOUNTS` (driver/launch.sh -> serve.sh, decode role
  only); standalone: `NIGHTLY_EXTRA_MOUNTS` (driver/dp_solo_launch.sh).
* Mono off (`ATOM_K3_MONO_DCP_PD_DECODE` "0" or unset).
* R10 = R9 + the above: `overrides/nightly-tp8dcp8-1p2d-c64-r10.yaml`, `runs/r10_launch.sh` (decode1 IP placeholder).
* The r3-fmoe tree contains r2c (b1d00719d is its base) and only adds the two commits above; R9's aiter overlay
  (`src/aiter-topk-longrow-ov`, AITER_TOPK_DECODE_LONG_ROW_SPLIT=1) is independent of the MoE (top-k of the DSA indexer).

## Upstream overlap (list from the coordinator's upstream check; not re-reviewed here)

* ROCm/ATOM #3637 (open): Kimi BF16 MoE front; overlaps the front of the chain (steps 1-2).
* ROCm/ATOM #4209, #4413: merged on `k3-455-dev` only (not on main).
* ROCm/aiter #7157 (open).
* ROCm/ATOM #3682, #4199: the fused router + top-k launch pattern for MiniMax / DSv4; the same shape as step 1 here.

This port takes the kernels from amd_kernels (Apache-2.0) at runtime rather than vendoring them; an upstream version
would land them in aiter (or depend on the #3637 / #7157 work) instead of a mounted checkout.

## Tests

`tests/models/test_kimi_k3_akr_moe.py`: off by default, MAX_M parsing, the preshuffle layout identity on GPU. 7 passed
(`runs/*_fmoe-unit-akr1`; again on the final commits, `runs/*_fmoe-unit-akr2`, in the image with amd_kernels on
PYTHONPATH). black + ruff clean on the changed files.
GSM8K through the server: 0.9900 (chain), 0.9925 (baseline).

## Tools

`notes/tp8dcp8/fmoe/`: chain_bench.py + chain_bench_job.sh (microbench), unit_job.sh (pytest + lint in the image),
moe_blocks.py (per-layer MoE block time from profiler traces). Server bench: notes/tp8dcp8/k2bw/bench_server.sh.
