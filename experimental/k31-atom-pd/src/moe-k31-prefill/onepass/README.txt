onepass/ : ROCm/aiter MXMOE GEMM1 `_mb2` (branch k31-mxmoe-onepass @61ea614a1 in scratch/upstream/moe-onepass/aiter)
as a read-only overlay for the serving image infx-k31-atom-prefill:main-pp.

- overlay/            5 files = image copies (image_orig/, md5 BASE_MD5) + onepass_vs_base.diff (branch diff vs 0f8e5c18d+#8297)
- mounts.env          PREFILL_MOE_KERNEL_MOUNTS for the prefill docker run (inert unless a tuned row names `_mb2`)
- kimik31_tp1_a4w4_tuned_mb2_fmoe.csv
                      8192-bucket row naming the new stage-1 kernel. NOT RECOMMENDED: fused_moe 4606 vs 4683 us
                      (-1.6%, node 130, uniform routing); #8641 `_ps` (pr8641/) measured -6..-7.5% for the same bucket.
                      Use only together with this overlay (an aiter without it rejects the `_mb2` token).
- Not combinable with pr8641/mounts.env (same files). Notes: notes/MOE_ONEPASS_STAGE1_2026-12-08.md
