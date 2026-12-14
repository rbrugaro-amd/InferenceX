W=/shared_nfs/rbrugaro/infx_k31_atom
bash $W/notes/tp8dcp8/longrow/kbench_job.sh dists none 'default@KB_DIST=narrow4 default@KB_DIST=narrow8 default@KB_DIST=narrow32 default@KB_DIST=tie8 split:16384:4@KB_DIST=narrow8 split:32768:2@KB_DIST=narrow8 single@KB_DIST=narrow8 adaptive@KB_DIST=narrow8' 60 80 120 --scen short,long48k,long64k,long94k,long112k,full
LINT_FILES="atom/model_ops/dcp_ops.py tests/test_dcp_topk_dump.py" bash $W/notes/tp8dcp8/rowcap/unit_job.sh longrow-dump $W/src/atom-k31-tp8-decode-r2d-topk tests/test_dcp_topk_dump.py
