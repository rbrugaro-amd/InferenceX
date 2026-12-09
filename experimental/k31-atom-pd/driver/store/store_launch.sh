#!/bin/bash
# store_launch.sh <label>: from the login node. Renders runs/<UTC>_store-<label>/plan.json and queues store_run.sh on s1.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1
IMG=${IMG:-rocm/atom-dev:nightly_202612071510}
IMG_ID=${IMG_ID:-sha256:723e4d1562441a4465d6c15dccfa7f1c89a606b82fb14f359c8a7bd3c14e37cb}
RUN_DIR=$W/runs/$(date -u +%Y%m%dT%H%MZ)_store-$LABEL; mkdir -p $RUN_DIR
python3 $DRV/store/store_plan.py --ref $W/runs/20261204T2243Z_solo-repro-spec-lmc200/plan.json \
  --client-ref $W/runs/20261207T2221Z_al-exp1-prefixoff/plan.json --out $RUN_DIR/plan.json --ip ${IP:-10.245.152.92} \
  --image $IMG --image-id $IMG_ID --gmu ${GMU:-0.95} --owner-gib ${OWNER_GIB:-100} --duration ${DURATION:-1200} --conc ${CONC:-24}
{ git -C $INFX_REPO log -1 --format='infx %H %s'; echo "image $IMG $IMG_ID"; echo "atom 2aaec2ffc01e272fd8260ea136b1cd0274dfa457"; echo "aiter e62e1a7e3b8b5ad0dfcc513df4038ecd5923ada0"; } > $RUN_DIR/SOURCES
printf 'PREFILL="s1:%s"\nDECODE=""\n' ${IP:-10.245.152.92} > $RUN_DIR/TOPOLOGY
echo "STAGES='${STAGES:-wait store weights serve arm client down}' bash $DRV/store/store_run.sh $RUN_DIR" | $RUNNER_DIR/q s1 store-$(basename $RUN_DIR)
echo "launched $RUN_DIR"
