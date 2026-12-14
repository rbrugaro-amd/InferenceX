# Backlog

Deferred upgrades and candidate items. Each one names what would close it.

## Deferred component upgrades (v2 image keeps the proven version)

| item | v2 image | candidate | why deferred | close when |
|---|---|---|---|---|
| aiter #9522 (quick RS/AG) | our squash of the earlier PR head | current PR head (draft, stacked on #8509) | head removed the `quick_rs_ag.py` API our ATOM prefill imports | #9522 merges, or we port `tp_row_comm.py` to the new API and A/B it |
| Mooncake #5584 (HIP GEM allocator) | 206d6340 + old #5584 diff, built in the image | upstream main + new #5584 head (48f01a89) | new head reworks the allocator, does not apply to 206d6340, untested | #5584 merges; then build main and A/B the KV transfer |
| libionic | host library mounted at runtime (Spur) | Pensando libionic 54.0-187 as in vLLM's image, no mount | not yet tested on Spur | image boots with ionic devices active and passes a P/D transfer without the mount |
| amd_kernels | b0f594c | b19cc9cc (vLLM image; amd-kernels PR #26 DCP8 context-gather branch, unmerged) | not validated in ATOM | gap analysis shows the DCP8 context gather matters, or PR #26 merges |
| prefill bf16 GEMM row 4096x256x7168 | dropped | hipBLASLt solidx 440194 tuned on ROCm 7.2.4 (x1.16 at that M) | hipBLASLt solution indices are library-version specific | re-tune that shape on the ROCm 10 image (one shape, minutes) |

## Upstream candidates

| item | where | note |
|---|---|---|
| TP8/DCP8 tuned GEMM rows (fp8 N,K = 4096,1536 and 18432,1536; bf16 256,7168) | aiter `model_configs` kimik3 tables | upstream has none of these shapes; same form as aiter #9177 (TP1 rows) |
