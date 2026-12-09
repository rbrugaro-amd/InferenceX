#!/bin/bash
# store_pp8_launch.sh <label>: from the login node. Renders the endpoints-dspark P/D plan for $IP, turns its PP8 x TP1
# DSpark prefill into one aggregated server with the Mooncake Store tier (store_pp8_plan.py), and queues
# prep_node.sh + store_pp8_run.sh on runner $RUNNER. Does not touch store_launch.sh / store_run.sh.
# Env: RUNNER (s1), IP (10.245.152.92), CONC (24), DURATION (1200), OWNER_GIB (100), GMU (prefill's), EAGER (on),
#      PD_PRODUCER (0; 1 = multi[mooncake producer + Store], startup coexistence check only), GSM8K_N (200),
#      STAGES (preflight store weights serve arm client down), STORE_IMG (nightly 202612071510).
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
LABEL=$1
[ -n "$LABEL" ] || { echo "usage: store_pp8_launch.sh <label>"; exit 2; }
RUNNER=${RUNNER:-s1}; IP=${IP:-10.245.152.92}
CONFIG_KEY=${CONFIG_KEY:-kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg}
SRT_RECIPE=${SRT_RECIPE:-override_2p1d_dp16_c48}
LOCAL_OVERRIDE=${LOCAL_OVERRIDE:-$W/overrides/endpoints-1p8-1d16-dspark-nolmc.yaml}
export IMAGE_LABEL="$IMG_PREFILL_SRC+$(cut -d' ' -f1 $W/src/overlay-k31-prefill-dspark-store/SOURCE_COMMIT | cut -c1-12)|mcstore"
RUN_DIR=$W/runs/$(date -u +%Y%m%dT%H%MZ)_store-pp8-$LABEL; mkdir -p $RUN_DIR
python3 $DRV/render.py --config-key $CONFIG_KEY --srt-recipe $SRT_RECIPE --prefill-ips "$IP" --decode-ips "192.0.2.1 192.0.2.2" \
  --out $RUN_DIR/pd_plan.json --local-override $LOCAL_OVERRIDE --image-profile endpoints-dspark --synthetic-al ${SYNTHETIC_AL:-off}
python3 $DRV/store/store_pp8_plan.py --plan $RUN_DIR/pd_plan.json --out $RUN_DIR/plan.json --ip $IP --conc ${CONC:-24} \
  --duration ${DURATION:-1200} --owner-gib ${OWNER_GIB:-100} --eager ${EAGER:-on} ${GMU:+--gmu $GMU} \
  $([ "${PD_PRODUCER:-0}" = 1 ] && echo --pd-producer) --client-ref $W/runs/20261207T2221Z_al-exp1-prefixoff/plan.json
{ git -C $INFX_REPO log -1 --format='infx %H %s'; echo "image $IMG_PREFILL_SRC $IMG_PREFILL_ID"
  echo "overlay $W/src/overlay-k31-prefill-dspark-store $(cat $W/src/overlay-k31-prefill-dspark-store/SOURCE_COMMIT)"
  echo "store image ${STORE_IMG:-rocm/atom-dev:nightly_202612071510}"; } > $RUN_DIR/SOURCES
cp $LOCAL_OVERRIDE $RUN_DIR/local_override.yaml
printf 'PREFILL="%s"\nDECODE=""\n' "$RUNNER:$IP" > $RUN_DIR/TOPOLOGY
echo "bash $DRV/prep_node.sh prefill 0 endpoints-dspark && STAGES='${STAGES:-preflight store weights serve arm client down}' GSM8K_N=${GSM8K_N:-200} STORE_IMG=${STORE_IMG:-rocm/atom-dev:nightly_202612071510} bash $DRV/store/store_pp8_run.sh $RUN_DIR" \
  > $RUN_DIR/queued_cmd.txt
[ "${DRY_RUN:-0}" = 1 ] && { echo "DRY_RUN: $RUN_DIR (not queued): $(cat $RUN_DIR/queued_cmd.txt)"; exit 0; }
$RUNNER_DIR/q $RUNNER store-pp8-$(basename $RUN_DIR) < $RUN_DIR/queued_cmd.txt
echo "launched $RUN_DIR"
