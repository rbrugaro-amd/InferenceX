# Kimi-K3.1-Pro ATOM P/D AgentX on Spur (InferenceX-local)

Goal: InferenceX AgentX, Kimi-K3.1-Pro FP4, C=48 on 32 MI355X GPUs, 2P (PP8 x TP1) + 1D (DP16 attention + EP16 MoE),
run locally on Spur and compared by hand with official InferenceX results.

## Source of truth

- Recipe: `InferenceX/inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/kimik3.1/atom/mi355x-fp4/agentx/disagg-variants.yaml`
- Config entry: `kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg` in `inferencex-e2e/configs/amd-master.yaml`
- Both live on the local branch `rbrugaro/kimik31-atom-pd-agentx` of /home/rbrugaro/code/InferenceX (not pushed).

`driver/render.py` turns that recipe point into `runs/<run>/plan.json` with srtctl's ATOM flag rules. The driver
exists because srtctl cannot launch this point: its ATOM backend refuses an endpoint spanning two nodes, and the
prefill and decode need different images.

## Layout

| path | what |
|---|---|
| `driver/spur.env` | site facts: images, weights, NIC, ports, image-patch mounts |
| `driver/render.py` | recipe + config entry -> plan.json (per-node argv/env, router argv, client env) |
| `driver/prep_node.sh` | per node: idle-GPU check, load/verify/tag image, decode overlay base-md5 check, optional prewarm |
| `driver/serve.sh` | per node: one `infx-<node>` container running `atom.entrypoints.openai_server` |
| `driver/arm.sh` | on prefill0: readiness, atomesh router, smoke, prefill gate, GSM8K gate, InferenceX AgentX client |
| `driver/launch.sh` / `stop.sh` | from the login node |
| `runner/` | own spur-exec runners + queues (`start_runner.sh JOB ROLE`, `q ROLE NAME < script`) |
| `src/` | copies of the endpoints artifacts the decode/prefill need (checksums in `SOURCES.md5`) |
| `hf-home/` | AgentX trace corpus `semianalysisai/cc-traces-weka-062126@23f152f6` |
| `runs/<UTC>_<label>/` | plan.json, per-node logs, router, gates, `results/` |

## Provenance of `src/` (copied 2026-12-04, endpoints space untouched)

| copy | from |
|---|---|
| `decode-overlay/` | `/shared_nfs/rbrugaro/n7_dev/dp16ep16/overlay/e651d8c8c` (ATOM `k3pd/dp16ep16`); `mounts.env` paths rewritten here |
| `opus-mla/atom_opus_mla.py` | `/shared_nfs/rbrugaro/n7_dev/mla/serving/atom/model_ops/` (96-head gate) |
| `aiter-fix/` | `/shared_nfs/rbrugaro/n7_dev/megamoe-internode/phase4/aiter_fix` (+ `BASE_MD5` vs aiter 0f8e5c18d) |
| `gemm-v2/` | `/shared_nfs/rbrugaro/n7_dev/dp16ep16/gemm_tune/v2/{fp8_final,bf16_final}` (tuned for K3 TP1 shapes) |
| `prefill-overlay/mooncake_hca.py` | `/shared_nfs/rbrugaro/n7_dev/atom-main-pp/overlay-hca/atom/utils/` |
| `tools/` | endpoints kit `ringshim3.c`, `stallprobe.py`, `gsm8k.py` (model name from `SERVED_MODEL_NAME`), reference copies of the endpoints server scripts |

Images are loaded read-only from `/shared_nfs/rbrugaro/n7_images` and tagged `infx-k31-atom-{prefill,decode}:*` on each node.
The FlyDSL JIT cache is per node (`/mnt/m2m_nobackup/rbrugaro/infx_k31/flydsl_cache`); the endpoints copy is partly root-only.

## Run

```bash
D=/shared_nfs/rbrugaro/infx_k31_atom
$D/runner/start_runner.sh <job> p0; ...p1, d0, d1        # one runner per allocation
CONFIG_KEY=kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg \
PREFILL="p0:<ip> p1:<ip>" DECODE="d0:<ip> d1:<ip>" PREWARM=1 \
GSM8K_N=400 GSM8K_MIN=0.95 PREFILL_GATE=1 CLIENT=0 \
  bash $D/driver/launch.sh bringup
bash $D/driver/stop.sh $D/runs/<run>
```

`CLIENT=0` stops after the gates with the servers up; `CLIENT=1` runs the 3600 s AgentX client.

## Known K3.1 deltas from the K3 endpoints stack

- Online `ptpc_fp8` must exclude `*self_attn.fused_qkv_a_proj*`, `*indexer.wk*`, `*indexer.weights_proj*`: K3.1 fuses
  every MLA layer's q_a/kv_a and DSA indexer projections into one BF16 GEMM and refuses to quantize it.
- `--index-cache-dtype fp8` is required (the NoPE index writer has no other dtype).
- ATOM's `recipes/Kimi-K3.1.md` validates only TP8/DCP8, BF16 KV; PP, DP attention, EP, KV transfer and online quant are untested on K3.1.
- AgentX sends `thinking: true`, temperature 1, top_p 0.95 (the endpoints stack served thinking off).
