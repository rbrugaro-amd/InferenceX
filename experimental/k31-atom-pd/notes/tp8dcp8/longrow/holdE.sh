W=/shared_nfs/rbrugaro/infx_k31_atom
OV=$W/scratch/longrow/ov-wip
D=$W/runs/20261211T0036Z_k31-longrow-r1-off/decode0
F=AITER_TOPK_DECODE_LONG_ROW_SPLIT=1
E=AITER_TOPK_DECODE_LONG_ROW_SPLIT_PART_ELEMENTS
P=AITER_TOPK_DECODE_LONG_ROW_SPLIT_MAX_PARTS
X=AITER_TOPK_DECODE_LONG_ROW_SPLIT_EXTRA_CTAS
LINT_FILES="aiter/ops/topk_decode_gate.py aiter/ops/flydsl/kernels/topk/topk_per_row_decode.py aiter/ops/flydsl/topk/topk_per_row.py op_tests/test_topk_per_row_long_row_split.py" PYTEST_K="gate or flag or public or graph" bash $W/notes/tp8dcp8/longrow/unit_aiter_job.sh lrs-quick $OV op_tests/test_topk_per_row_long_row_split.py
KB_DIST=file:$D/topk_dump.rank0.pt,$D/topk_dump.rank1.pt bash $W/notes/tp8dcp8/longrow/kbench_job.sh lrs-real $OV "default default@$F lrs@$E=32768+$P=4 lrs@$E=8192+$P=16 lrs@$E=12288+$P=8 lrs@$E=24576+$P=4 lrs@$E=16384+$P=8+$X=128 lrs@$E=65536+$P=2" 60 80 85 120 --scen real,realshort
