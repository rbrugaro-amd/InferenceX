offsite_sp801/: offsite/kimik31_tp1_a4w4_tuned_ps_fmoe.csv with kernelName2 of the 8192 and 16384 rows switched to
flydsl_moe2_layout_afp4_wfp4_bf16_t128x256x128_reduce_sbm128_sp801 (stage-2 tile order; 2048/4096 rows unchanged, 4096 keeps _nt).
mounts.env = drop-in for offsite/mounts.env (same PREFILL_MOE_MOUNTS variable; includes the pr8641 kernel overlay).
Validated 2026-12-09 on node 040, serving image + pr8641 overlay, production fused_moe, median of 3x20 calls:
  8139 tok: 4409 -> 4361 us (-1.1%)   12000: 5071 -> 4990 (-1.6%)   8192: 4402 -> 4331 (-1.6%)   16384: -0.7% (first run)
  skewed routing (std 2) 8139 / 12000: +0.0% / +0.2%;  output md5 identical to the current table in every case.
Log: validation_node040.log. Analysis: notes/MOE_STAGE2_P1_2026-12-09.md.
