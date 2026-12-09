#!/bin/bash
# dp_solo_launch.sh <label>: from the login node. The recipe point's multi-node DP decode as one standalone server
# (dp_solo_plan.py) on DECODE="runner0:ip0 runner1:ip1", then gate, GSM8K and optionally the AgentX client.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
source $INFX_REPO/benchmarks/check_env.sh
LABEL=$1
check_env_vars LABEL SYNTHETIC_AL CONFIG_KEY SRT_RECIPE IMAGE_PROFILE LOCAL_OVERRIDE DECODE CONC GSM8K_N CLIENT
case $IMAGE_PROFILE in
  nightly1204) export IMAGE_LABEL="$IMG_NIGHTLY_REF+atom@$(git -C $ATOM_SRC_NIGHTLY rev-parse --short=12 HEAD)" ;;
  endpoints) export IMAGE_LABEL="$IMG_PREFILL_SRC|$IMG_DECODE_SRC" ;;
  endpoints-dspark) export IMAGE_LABEL="$IMG_PREFILL_SRC|$IMG_DECODE_SRC+$(cut -d' ' -f1 $W/src/overlay-k31-prefill-dspark/SOURCE_COMMIT | cut -c1-12)|$(cut -d' ' -f1 $W/src/overlay-k31-decode-dspark/SOURCE_COMMIT | cut -c1-12)" ;;
esac
RUN_DIR=$W/runs/$(date -u +%Y%m%dT%H%MZ)_$LABEL; mkdir -p $RUN_DIR
ips() { for e in $1; do printf '%s ' ${e##*:}; done; }
python3 $DRV/render.py --config-key $CONFIG_KEY --srt-recipe $SRT_RECIPE --prefill-ips "192.0.2.1 192.0.2.2" --decode-ips "$(ips "$DECODE")" \
  --out $RUN_DIR/pd_plan.json --local-override $LOCAL_OVERRIDE --image-profile $IMAGE_PROFILE --synthetic-al $SYNTHETIC_AL
(cd $DRV && python3 dp_solo_plan.py --plan $RUN_DIR/pd_plan.json --out $RUN_DIR/plan.json --conc $CONC)
git -C $INFX_REPO log -1 --format='infx %H %s' > $RUN_DIR/SOURCES
cp $LOCAL_OVERRIDE $RUN_DIR/local_override.yaml
printf 'PREFILL=""\nDECODE="%s"\n' "$DECODE" > $RUN_DIR/TOPOLOGY
i=0; for e in $DECODE; do
  echo "bash $DRV/serve.sh $RUN_DIR decode$i" | $RUNNER_DIR/q ${e%%:*} dpsolo-$(basename $RUN_DIR)
  i=$((i + 1)); done
FIRST=${DECODE%% *}
echo "export CLIENT=$CLIENT GSM8K_N=$GSM8K_N; bash $DRV/solo_arm.sh $RUN_DIR" | $RUNNER_DIR/q ${FIRST%%:*} dpsolo-arm-$(basename $RUN_DIR)
echo "launched $RUN_DIR"
