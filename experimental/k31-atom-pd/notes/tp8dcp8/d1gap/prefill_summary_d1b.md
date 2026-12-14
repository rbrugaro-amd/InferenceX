| window | steps | wall s | tokens | tok/step | us/token | GPU idle % | wall in steps <4K tok % | mean period of steps <1.5K tok (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P10 | 23 | 9.80 | 111640 | 4854 | 87.8 | 17.5 | 48 | 542 |
| P30 | 15 | 8.34 | 50036 | 3336 | 166.6 | 36.3 | 65 | 701 |
| P50 | 23 | 9.99 | 142621 | 6201 | 70.1 | 7.7 | 18 | 363 |
| S1 | 16 | 5.68 | 131072 | 8192 | 43.3 | 0.4 | 0 | nan |
| S2 | 17 | 5.66 | 139264 | 8192 | 40.7 | 0.5 | 0 | nan |
| S3 | 5 | 5.01 | 40960 | 8192 | 122.4 | 51.9 | 0 | nan |
| R5a | 16 | 5.30 | 131072 | 8192 | 40.4 | 0.4 | 0 | nan |
| R5b | 17 | 5.23 | 139264 | 8192 | 37.5 | 0.5 | 0 | nan |
| V | 9 | 8.64 | 147857 | 16429 | 58.4 | 1.3 | 0 | nan |
| ATOM P/D +10/+30/+50 | 61 | 28.13 | 304297 | 4988 | 92.4 | 19.6 | 43 | 599 |
| ATOM standalone r4 (level 3) | 38 | 16.36 | 311296 | 8192 | 52.5 | 16.2 | 0 | nan |
| ATOM standalone r5-all (level 3) | 33 | 10.53 | 270336 | 8192 | 38.9 | 0.4 | 0 | nan |
| vLLM P/D | 9 | 8.64 | 147857 | 16429 | 58.4 | 1.3 | 0 | nan |

| us per prompt token (wall-attributed) | ATOM P/D full (>=7K tok) (n=25) | ATOM standalone r4 8K, ctx<=140K (n=32) | ATOM standalone r5 8K, ctx<=140K (n=32) | vLLM full (>=17K tok) (n=7) | ATOM P/D small (<4K tok) (n=25) |
|---|---:|---:|---:|---:|---:|
| Comm: SP/row-tail RS/AG + TP all-reduce | 15.79 | 5.51 | 8.67 | 6.37 | 78.50 |
| MoE experts (MegaMoE EP8 / MXFP4 stage1+2) | 6.72 | 6.41 | 6.42 | 12.38 | 15.14 |
| Dense GEMM fp8 | 6.42 | 5.74 | 5.77 | 0.00 | 8.85 |
| KDA (f/b gemm, conv, recurrence, gated norm, state) | 3.11 | 8.85 | 2.78 | 1.53 | 3.32 |
| Dense GEMM bf16 | 2.88 | 2.50 | 2.50 | 10.56 | 12.86 |
| MLA attention (sparse attn, LSE combine, KV write) | 3.46 | 3.46 | 3.47 | 1.56 | 3.76 |
| Norm / quant / elementwise / misc | 4.32 | 2.37 | 2.03 | 1.28 | 4.77 |
| Comm: DCP gathers / context push / ShardQ / a2a | 3.76 | 0.90 | 0.91 | 3.44 | 8.72 |
| DSA indexer (q/k quant, logits, top-k, DCP merge) | 2.11 | 1.48 | 1.47 | 4.41 | 3.16 |
| AttnRes (standalone) | 1.20 | 1.14 | 1.16 | 0.69 | 5.53 |
| MoE latent tail (latent AR+norm+up) / slot reduce / act | 1.34 | 1.32 | 1.33 | 0.21 | 1.11 |
| Memcpy DtoD | 1.53 | 0.32 | 0.44 | 0.00 | 0.20 |
| MoE router + latent down + quant + sort | 0.42 | 0.47 | 0.41 | 0.07 | 1.37 |
| Comm: symmetric-memory / peer barriers | 0.00 | 0.00 | 0.00 | 2.17 | 0.00 |
| Memcpy DtoH | 0.30 | 0.00 | 0.00 | 0.00 | 1.34 |
| Drafter-only kernels (markov, SWA attn, draft MLP) | 0.00 | 0.00 | 0.00 | 0.26 | 0.00 |
| Memcpy HtoD | 0.06 | 0.01 | 0.01 | 0.01 | 0.17 |
| LM head + vocab exchange | 0.01 | 0.00 | 0.00 | 0.05 | 0.03 |
| P/D-offload (LMCache pack/unpack) | 0.02 | 0.00 | 0.00 | 0.00 | 0.05 |
| = busy | 53.45 | 40.49 | 37.36 | 44.99 | 148.90 |
| = idle | 2.79 | 0.17 | 0.17 | 0.75 | 86.95 |
| = period | 56.23 | 40.66 | 37.53 | 45.75 | 235.85 |
| mean tokens a step | 7880 | 8192 | 8192 | 17874 | 2043 |
| mean period ms | 443 | 333 | 307 | 818 | 482 |
| mean ctx a request (K tok, ATOM) | 102 | 73 | 73 | n/a | 121 |
