# Committed overlay: base check, full unit tests (new file; stock decode tests with the flag off and on), and the final
# microbench (flag off / on through the public entry point; warm, and after a TLB sweep) on synthetic and real planes.
W=/shared_nfs/rbrugaro/infx_k31_atom
source $W/driver/spur.env
OV=${OV:-$W/src/aiter-topk-longrow-ov}
# a decode container that was just removed can hold its memory for a minute: wait (max 5 min) for idle GPUs
for i in $(seq 30); do u=$(timeout 60 rocm-smi --showmeminfo vram | awk '/Used/{s+=$NF} END{printf "%d", s/2^30}'); [ "$u" -le 16 ] && break; sleep 10; done
bash $W/driver/check_overlay_base.sh $IMG_NIGHTLY $OV
LINT_FILES="aiter/ops/topk_decode_gate.py aiter/ops/flydsl/kernels/topk/topk_per_row_decode.py aiter/ops/flydsl/topk/topk_per_row.py op_tests/test_topk_per_row_long_row_split.py" bash $W/notes/tp8dcp8/longrow/unit_aiter_job.sh lrs-full $OV op_tests/test_topk_per_row_long_row_split.py
PYTEST_K="decode" bash $W/notes/tp8dcp8/longrow/unit_aiter_job.sh stock-decode-off $OV op_tests/test_topk_per_row.py
UNIT_ENV="-e AITER_TOPK_DECODE_LONG_ROW_SPLIT=1" PYTEST_K="decode" bash $W/notes/tp8dcp8/longrow/unit_aiter_job.sh stock-decode-on $OV op_tests/test_topk_per_row.py
F=AITER_TOPK_DECODE_LONG_ROW_SPLIT=1
V="default default@$F default@KB_PREP=tlb:64:2048 default@$F+KB_PREP=tlb:64:2048 default@KB_PREP=tlb:16:4 default@$F+KB_PREP=tlb:16:4"
bash $W/notes/tp8dcp8/longrow/kbench_job.sh final-randn $OV "$V" 60 80 120 --scen short,s16,long64k,long94k,long112k,longfull
D=$W/runs/20261211T0036Z_k31-longrow-r1-off/decode0
KB_DIST=file:$D/topk_dump.rank0.pt,$D/topk_dump.rank1.pt bash $W/notes/tp8dcp8/longrow/kbench_job.sh final-real $OV "$V" 60 80 85 120 --scen real,realshort
