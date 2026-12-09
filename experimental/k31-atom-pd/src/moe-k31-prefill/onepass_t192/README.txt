onepass_t192/: branch k31-mxmoe-onepass-t192 @99c64b3db (192-row `_mb2` tile + B double buffer) as a serving-image overlay.
Bind-mounted check on node 040 (2026-12-09): bit-identical; 8192 uniform stage 1 -12.3%, fused_moe -7.8%.
CSV kimik31_tp1_a4w4_tuned_mb2_fmoe.csv (8192 row, us 4257.6) is NOT for serving until real prefill routing is measured:
skewed routing at 8192 is +31% (stage 1). See notes/MOE_ONEPASS_STAGE1_2026-12-09_addendum.md.
