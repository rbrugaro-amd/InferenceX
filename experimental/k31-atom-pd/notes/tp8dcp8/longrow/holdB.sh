W=/shared_nfs/rbrugaro/infx_k31_atom
source $W/driver/spur.env
D=$W/runs/20261211T0036Z_k31-longrow-r1-off/decode0
docker run --rm --network none -v /shared_nfs:/shared_nfs --entrypoint python3 $IMG_NIGHTLY $W/notes/tp8dcp8/longrow/dump_stats.py $D/topk_dump.rank0.pt $D/topk_dump.rank5.pt > $W/runs/20261211T0036Z_k31-longrow-r1-off/decode0/../dump_stats.txt 2>&1
KB_DIST=file:$D/topk_dump.rank0.pt,$D/topk_dump.rank1.pt bash $W/notes/tp8dcp8/longrow/kbench_job.sh real none 'default single split:32768:2 split:16384:2 split:16384:4 split:16384:8 split:8192:4 adaptive' 60 80 85 120 --scen real,realshort
