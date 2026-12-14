#!/bin/bash
# launch.sh <run_label>: from the login node. Renders the plan, queues prep + serve on every node's runner, then arm.sh
# on the first prefill. PREFILL="runner:ip ..." DECODE="runner:ip ...".
set -eo pipefail
source "$SITE_ENV"
source $INFX_REPO/benchmarks/check_env.sh
LABEL=$1
check_env_vars LABEL IMAGE CONFIG_KEY SRT_RECIPE LOCAL_OVERRIDE PREFILL DECODE PREWARM STAGGER_S SYNTHETIC_AL GSM8K_N \
  GSM8K_MIN PREFILL_GATE CLIENT

RUN_DIR=$RUNS_DIR/$(date -u +%Y%m%dT%H%MZ)_$LABEL
mkdir -p $RUN_DIR
ips() { for e in $1; do printf '%s ' ${e##*:}; done; }
python3 $DRV/render.py --config-key $CONFIG_KEY --srt-recipe $SRT_RECIPE --prefill-ips "$(ips "$PREFILL")" \
  --decode-ips "$(ips "$DECODE")" --out $RUN_DIR/plan.json --local-override $LOCAL_OVERRIDE --image "$IMAGE" \
  --synthetic-al $SYNTHETIC_AL
# PLAN_PATCH (optional): a script run on the rendered plan, e.g. a per-node env A/B inside one run.
if [ -n "$PLAN_PATCH" ]; then python3 $PLAN_PATCH $RUN_DIR/plan.json; cp $PLAN_PATCH $RUN_DIR/; fi
{ git -C $INFX_REPO log -1 --format='infx %H %s'; git -C $INFX_REPO status --short; git -C $INFX_REPO diff HEAD; } > $RUN_DIR/SOURCES
[ "$LOCAL_OVERRIDE" = none ] || cp $LOCAL_OVERRIDE $RUN_DIR/local_override.yaml
printf 'PREFILL="%s"\nDECODE="%s"\n' "$PREFILL" "$DECODE" > $RUN_DIR/TOPOLOGY

i=0; for e in $PREFILL; do
  echo "bash $DRV/prep_node.sh $IMAGE $PREWARM && bash $DRV/serve.sh $RUN_DIR prefill$i" | $DRV/q ${e%%:*} serve-$(basename $RUN_DIR)
  i=$((i + 1)); done
i=0; for e in $DECODE; do
  echo "bash $DRV/prep_node.sh $IMAGE $PREWARM && sleep $((i * STAGGER_S)) && bash $DRV/serve.sh $RUN_DIR decode$i" | $DRV/q ${e%%:*} serve-$(basename $RUN_DIR)
  i=$((i + 1)); done
FIRST=${PREFILL%% *}
echo "export GSM8K_N=$GSM8K_N GSM8K_MIN=$GSM8K_MIN PREFILL_GATE=$PREFILL_GATE CLIENT=$CLIENT; bash $DRV/arm.sh $RUN_DIR" | $DRV/q ${FIRST%%:*} arm-$(basename $RUN_DIR)
echo "launched $RUN_DIR"
