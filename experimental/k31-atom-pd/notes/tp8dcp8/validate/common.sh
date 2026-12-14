#!/bin/bash
# common.sh: sourced by the D0-D8 validation scripts (notes/TP8_DCP8_KERNEL_WORK_PLAN_2026-12-10.md section 2 D).
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
VAL=$W/notes/tp8dcp8/validate
PREFILL_R2=$W/src/atom-k31-tp8-prefill-r2
DECODE_R2=$W/src/atom-k31-tp8-decode-r2
BASE_TREE=$W/src/atom-k31-ring-pd            # 2316b3a7a: what run 20261210T0146Z served
MONO_TREE=$W/src/atom-k31-ring-pd-mono       # 7f5d7675e
R2_OVERRIDE=$W/overrides/nightly-tp8dcp8-1p2d-c64-r2.yaml
AITER_QR_RS_AG=$W/src/aiter-qr-rs-ag         # aiter#8968 + #9522 over b1bf2baa8
AITER_QR_RS=$W/src/aiter-qr-rs               # aiter#8968 alone
# verdict <run_dir> <name> <PASS|FAIL> <detail>: one line in <run_dir>/VERDICT and the log.
verdict() { echo "$(date -u +%FT%TZ) $2 $3 $4" | tee -a $1/VERDICT; }
# gsm8k_acc <run_dir>: the accuracy solo_arm.sh / arm.sh logged, or empty.
gsm8k_acc() { tail -1 $1/gsm8k.log 2>/dev/null | sed -n 's/^gsm8k 5-shot greedy: \([0-9.]*\) on.*/\1/p'; }
