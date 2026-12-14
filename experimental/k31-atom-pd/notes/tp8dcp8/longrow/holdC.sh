W=/shared_nfs/rbrugaro/infx_k31_atom
D=$W/runs/20261211T0036Z_k31-longrow-r1-off/decode0
KB_DIST=file:$D/topk_dump.rank0.pt,$D/topk_dump.rank1.pt bash $W/notes/tp8dcp8/longrow/kbench_job.sh realprep none 'default@KB_PREP=copy default@KB_PREP=flush split:32768:2@KB_PREP=flush split:16384:4@KB_PREP=flush split:16384:2@KB_PREP=flush single@KB_PREP=flush adaptive@KB_PREP=flush split:8192:8@KB_PREP=flush' 60 80 85 120 --scen real,realshort
