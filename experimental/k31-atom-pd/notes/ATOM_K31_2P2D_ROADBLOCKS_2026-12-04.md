# Kimi-K3.1-Pro on ATOM: roadblocks to the endpoints 2P/2D layout for AgentX (status 2026-12-04)

Target: the endpoints record layout, moved from Kimi-K3 to Kimi-K3.1-Pro:
**2 x PP8xTP1 prefill** (LMCache CPU tier, PP mailbox, kv_balanced split) **+ 2 x TP8/DCP8 decode**, Mooncake P/D,
atomesh `dp_sticky`, DSpark drafter. Variant: 2P + one DP16/EP16 decode over 2 nodes ("2P/1D(16)").

What runs today on K3.1 (Spur, 3 nodes): **1P (TP8/DCP8) + 2D (TP8/DCP8)**, Mooncake, DSpark through P/D, GSM8K 0.9925 on
400, DSpark acceptance ~82% (4.3 tok/fwd at 4 draft tokens). No valid AgentX number yet (prefill offload stall, R7).
Workspace map: `/shared_nfs/rbrugaro/infx_k31_atom/README.md`. Tags: [M] measured on our nodes, [R] read in code.

## 1. Blockers (each one stops the 2P/2D layout as is)

| # | Area | Blocker | Where / evidence | Status | What it takes |
|---|---|---|---|---|---|
| R1 | Prefill PP | P/D refuses PP > 1 for a model with a sparse MLA indexer: `kimi_linear disaggregated serving does not support pipeline parallelism with a sparse MLA indexer` | `atom/model_ops/attentions/kimi_mla_gdn_attn.py` `_with_kda_disagg_regions`; same on upstream main [R]; hit at startup on the PP8 prefill [M] (`runs/20261204T1644Z_nospec1`) | **open** | Per-stage placement of the DSA index-cache regions, the way `_pp_consumer_region_indices` places MLA rows and KDA slots by layer (index regions exist only on the 24 DSA layers, numbered over their own kind). Upstream-quality ATOM change + P/D test PP8 -> TP8/DCP8. |
| R2 | Drafter | The released K3.1 drafter (`Inferact/Kimi-K3.1-Pro-DSpark`: speculators format, 5 GQA layers, 2048-token sliding window, taps 76-92) does not load on the images' ATOM nor on main | `get_hf_config` has no speculators path; ROCm/ATOM#4102 (draft) adds it [R] | **partly solved** | #4102 + our patches (R3, R4) run it in P/D with PP=1. Still needed for 2P/2D: the ring under PP (#4102 refuses PP): ring planes live in the KDA state slot of the stage(s) that own the draft; aux taps 75-91 (0-based) sit on the last 1-2 PP stages (PP aux relay exists for K3's GQA drafter, 0106); P/D region placement per stage (overlaps R1). |
| R3 | Drafter x P/D | #4102 refuses P/D ("P/D moves state_slot_regions, which do not include it") | #4102 `_check_window_ring` [R] | **solved (ours)** | Branch `infx/k31-dspark-ring-pd` (main-based, not pushed): ring K/V + tag planes published as Mooncake slot regions after the KDA state, TP split described, P/D allowed over Mooncake (MoRIIO and PP still refused), unit tests. Verified on GPUs [M]. Needs upstreaming into/after #4102. |
| R4 | Drafter x CPU tier | Ring KV registered as plain KV crashes `lmcache_offload`'s dense codec (`KV tensor size ... not divisible by num_blocks`) | [M] `runs/20261204T1800Z_nightly-dspark-1p2d-c` | **solved (ours)** | Ring tensors bound as `per_request_state` (state tier carries them); commit on the same branch, test added. |
| R5 | DP16 decode | A DP-attention decode (TP1 per rank) can only receive KDA state from a TP1 prefill: Mooncake needs decode TP % prefill TP == 0 for the TP-sharded slot state; K3.1 at TP1 needs PP -> R1 | `mooncake_connector.py` (`Decode TP ... is not a multiple of prefill TP`) [R] | **open** (only for 2P/1D(16)) | R1, or TP8 -> TP1 slot merge in the Mooncake connector. Not needed for 2P/2D (TP8 decode). |
| R6 | Images | The endpoints patch stack sits on ATOM 380aeb8 (Nov 27); #4102 and the K3.1 drafter work sit on Dec 4 main | `n7/images/main-{pp,ar}/STACK.md`; #4102 base ed0e6f6 | **open** | Rebuild the prefill and decode stacks on current main: PP mailbox (#3949), kv_balanced + per-stage checkpoint store (#3594 port), state supersede, GQA own-pool relay (0105/0106) -> likely superseded by the ring, P0108/P0109, pool-scale bytes, decode prefix reuse (0028), GEM pool (0029), host tier, opus MLA 96-head, DP16 overlay. GEM pool + per-GPU HCA already ported to the nightly branch (`infx/k31-dspark-ring-pd-nightly1204`). |
| R7 | Prefill CPU tier | Prefill steps stall waiting on LMCache/state-offload saves under sustained AgentX load | see `PREFILL_STATE_OFFLOAD_SLOWDOWN_2026-12-04.md` + endpoints reply | **open, under test** | NUMA `auto`: a save is abandoned after 330 s at the first long prompts [M]. NUMA unset: healthy 18 min, then ~165 s per step on state saves [M]. Same family as the endpoints PP8 stall (not root-caused). Single-node repro with memory sampling + py-spy running on node 236. Candidates: host-memory pressure (1.6 TiB pinned at 200 GiB/rank + page cache; endpoints used 160), THP/compaction, the ring in the state entry. |

## 2. Cluster / platform items (Spur MI355X, Pollara SR-IOV VFs)

| # | Item | Status |
|---|---|---|
| C1 | Upstream ATOM cannot map a GPU to its NIC on these VMs (`cannot tell GPU ...'s NIC from the PCI topology`) | Ported the endpoints `ATOM_MOONCAKE_IB_DEVICE_FMT=ionic_{gpu}` hunk to the nightly branch (local, "spur:" commit) [M] |
| C2 | dma-buf KV registration counted twice by KFD: GMU 0.95/0.90 OOM at the first NCCL setup without the GEM pool [M] | Ported 0029 GEM pool + Mooncake 206d6340+#5584 ROCm 7.2.4 build; 0.95/0.90 run [M] |
| C3 | Image libionic (ABI 54) vs host ionic_rdma: host `libionic.so.1.1.2410` mounted over it (nightly too) | in the driver |
| C4 | Two-node DP16 decode: NCCL store wait (300 s) times out when the two nodes load weights at different speeds [M] | prewarm both nodes (endpoints practice); only matters for 2P/1D(16) |
| C5 | Burst allocations preempted 3 times on 2026-12-04 (382704, 384068, 382703) | runs need non-preemptible nodes or short windows |

## 3. K3.1 model deltas we had to handle (resolved)

- Online `ptpc_fp8` must exclude `*self_attn.fused_qkv_a_proj*`, `*indexer.wk*`, `*indexer.weights_proj*` (K3.1 fuses q_a/kv_a and
  the DSA indexer projections into one BF16 GEMM and refuses quantizing it) [R]; `--index-cache-dtype fp8` required (ATOM rejects
  fp4 for K3.1's NoPE indexer; vLLM runs an MXFP4 indexer cache) [R].
- Prefill GMU >= 0.84 with the drafter on the nightly (0.80 left a 7 GB deficit) [M]; with the GEM pool 0.95 works [M].
- Numerics: ATOM's own K3.1 recipe validates only TP8/DCP8 + BF16 KV; we run FP8 KV + online FP8 and measure GSM8K 0.985-0.9925 [M].
- K3.1 MoE config equals K3's (config diff: only arch name + `dsa_config`), so the MegaMoE / fused-MoE tuning carries; the K3 TP1
  GEMM tables do not cover the new fused BF16 indexer projection shapes.

## 4. Smaller issues seen (not blocking)

- `upload_numpy` allocates a fresh pinned host block (0.5-4 MB) on every prefill step past its 512 KiB limit (thousands per run) [M].
- #4102's own `test_kpool_tail_relocation_uses_raw_slot_indices` fails with and without our patch (`_window_ring` reads
  `model_runner.config`, which that test's fake lacks) [M] - report to the PR author.
- `thinking: true` smoke once returned `391message` (template marker leak) on one run; not reproduced since.

## 5. Suggested order

1. R7 (prefill offload stall): without it no AgentX number on any layout. In progress (single-node repro, then no-drafter and
   LMCache 160 GiB A/Bs).
2. Get the 1P3D/2P2D TP8 number with DSpark on the nightly branch (R3/R4 done) -> first comparison point vs vLLM PR #5313.
3. Upstream R3/R4 (to #4102's author) and C1 (as an option, not a default).
4. R1 (PP + DSA index placement) and the PP half of R2 -> unlocks the PP8 prefill; then R6 (rebase the endpoints stack on main).
5. R5 only if the DP16 decode is still wanted for K3.1.
