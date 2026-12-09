# Addendum 2026-12-09 to MOE_ONEPASS_STAGE1_2026-12-08.md: node 040 runs (02:32-02:46Z)

All runs are on node 040 (p0), serving image, files from md5-logged snapshots:
- HEAD `61ea614a1` = `b6cd222e…`
- t192 `99c64b3db` = `3e4185ed…`
- pr8641 overlay = `e371e14f…`

Logs are in `scratch/upstream/moe-onepass/work/out/final/`. Units are us, median of 3 × 20 calls. Same harness and node
for every column; base = `128x256x256_situv2`.

## Correctness
`k31-mxmoe-onepass-t192` (192-row tile, B double-buffered):
- pytest 9/9.
- `--k31` at 1800 / 4096 / 8139 / 8192 / 12000 / 16384 tokens, uniform and skew 2.0: **0 bytes differ** (live codes,
  live scales, fused_moe output).
- ISA: 256 VGPRs, 2 VGPR spills, 18 SGPR spills, 118 KB LDS.

The serving overlays, bind-mounted exactly as in prefill, are byte-equal at 8139 and 8192:
- `src/moe-k31-prefill/onepass/` (HEAD);
- `src/moe-k31-prefill/onepass_t192/`.

## Stage 1, uniform routing (stage 1 alone; fused_moe in brackets)
| tokens | base | `_mb2` HEAD | `_mb2` t192 | #8641 `_ps` | `_ks2_ad1_ps` |
|---|---|---|---|---|---|
| 1800 | 1976-1984 | +13.3% (+8.6%) | +5.4% (+3.0%) | −0.8% (−0.4%) | −0.8% (−0.5%) |
| 4096 | 1844-1983 | +20.3% (+13.9%) | +14.8% (+9.3%) | −4.0% (−0.5%) | −4.1% (−0.7%) |
| 8139 | 2873-2885 | −2.4% (−0.8%) | **−12.1% (−7.7%)** | −6.9% (−4.7%) | −7.2% (−4.9%) |
| 8192 | 2915-2931 | −3.0% (−1.2%) | **−12.8% (−7.7%)** | −8.0% (−5.0%) | −8.0% (−5.0%) |
| 12000 | 3211-3240 | +6.2% (+4.2%) | +25.6% (+17.3%) | −0.3% (−0.5%) | −0.8% (−1.0%) |
| 16384 | 4331-4343 | +42.5% (+27.3%) | +29.6% (+18.3%) | −3.9% (−2.6%) | −4.1% (−2.6%) |

Overlay-mounted t192 at 8192 tokens: stage 1 2898 → 2540 (−12.3%), fused_moe 4600 → 4244 (−7.8%). At 8139 tokens:
−10.7% (−6.3%).

## Skewed routing (logit offset std 2; most experts get 1 block, a few get many)
| tokens | base | `_mb2` HEAD | `_mb2` t192 | `_ps` |
|---|---|---|---|---|
| 8192 | 1961-1967 | +22.1% (+16.5%) | +31.2% (+20.4%) | −1.6% (−1.4%) |
| 16384 | 3554-3556 | +33.5% (+21.6%) | +37.2% (+24.0%) | +0.2% (0.0%) |

## Reading
- **What t192 achieves:** it is the first `_mb2` that beats `_ps` at the 8192 bucket with uniform routing, by
  −12.8% vs −8.0% on stage 1 and −7.7% vs −5.0% on fused_moe. That is half of the 25% target.
- **Why:** the freed registers hold a second K tile of B, as the cache-resident experiment predicted.
- **Where it loses:** wherever experts are not "two blocks with a short second one":
  - 1-block experts (≤4096 tokens, or skewed routing) run as solo 192-row tiles, at one workgroup per CU;
  - full second blocks (12000 / 16384 tokens) split into two solo tiles.
  - Skewed routing at 8192 is +31%.
- **Deployment:**
  - Do not put t192 in a serving CSV until real prefill routing is measured. If real routing looks like the skewed
    case, it loses.
  - `_ps` is never worse than the base kernel on these runs.
  - A host-side choice is possible, since the 2-block share is known after sorting: fall back to the plain kernel
    when, for example, fewer than ~70% of experts have exactly 2 blocks.
  - Next kernel step: make solo tiles cheap (a 128-row variant within the same persistent kernel).
