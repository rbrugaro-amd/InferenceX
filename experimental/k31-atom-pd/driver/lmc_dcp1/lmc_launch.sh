#!/bin/bash
# lmc_launch.sh <label>: the LMCache arm of the CPU-tier A/B. The Store run's exact plan (same image 2aaec2ffc, TP8/DCP1,
# no drafter, C24, GMU 0.95, DURATION 1200) with lmcache_offload in place of mooncake_store, LMCache sized like the
# Store (800 GiB), NUMA mode unset. Runs on s1 (106) through store_run.sh without the store stage.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1
REF=$W/runs/20261207T2312Z_store-mc800-gmu95-dmabuf
RUN_DIR=$W/runs/$(date -u +%Y%m%dT%H%MZ)_lmc-$LABEL; mkdir -p $RUN_DIR
python3 - $REF/plan.json $RUN_DIR/plan.json ${LMC_GIB:-800} <<'PY'
import json, sys
p = json.load(open(sys.argv[1])); n = p["nodes"][0]; argv = n["argv"]
argv[argv.index("--kv-transfer-config") + 1] = '{"kv_connector":"lmcache_offload","kv_role":"offload"}'
n["env"] = {k: v for k, v in n["env"].items() if not k.startswith(("MC_", "MOONCAKE_"))}
n["env"].update(LMCACHE_LOCAL_CPU="True", LMCACHE_MAX_LOCAL_CPU_SIZE=sys.argv[3], LMCACHE_CHUNK_SIZE="1024",
                OFFLOAD_STATE_CPU_SIZE="128", OFFLOAD_GPU_STAGING_CHUNKS="32", OFFLOAD_LOOKUP_DEFER_S="0")
n["env"].pop("OFFLOAD_LOAD_WORKERS", None)
p["client_env"].update(KV_OFFLOAD_BACKEND="lmcache", KV_OFFLOAD_BACKEND_METADATA='{"name":"lmcache"}')
p["recipe"] = p["recipe"].replace("mcstore800", f"lmc{sys.argv[3]}")
json.dump(p, open(sys.argv[2], "w"), indent=1)
print("plan ->", sys.argv[2], p["recipe"])
PY
cp $REF/SOURCES $RUN_DIR/SOURCES; cp $REF/TOPOLOGY $RUN_DIR/TOPOLOGY
echo "STAGES='weights serve arm client down' bash $DRV/store/store_run.sh $RUN_DIR" | $RUNNER_DIR/q s1 lmc-$(basename $RUN_DIR)
echo "launched $RUN_DIR"
