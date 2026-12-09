#!/bin/bash
# solo_launch.sh <label>: from the login node. One aggregated TP8 server on runner $RUNNER (ip $IP) built from the
# P/D recipe's prefill (solo_plan.py), plus diagnostics and the AgentX client.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
source $INFX_REPO/benchmarks/check_env.sh
LABEL=$1
check_env_vars LABEL SYNTHETIC_AL CONFIG_KEY SRT_RECIPE IMAGE_PROFILE LOCAL_OVERRIDE RUNNER IP CONC SPEC LMCACHE_GIB NUMA_MODE PREFIX_CACHE EXTRA_INPUTS DURATION CLIENT
case $IMAGE_PROFILE in
  nightly1204) export IMAGE_LABEL="$IMG_NIGHTLY_REF+atom@$(git -C $ATOM_SRC_NIGHTLY rev-parse --short=12 HEAD)" ;;
  endpoints) export IMAGE_LABEL="$IMG_PREFILL_SRC|$IMG_DECODE_SRC" ;;
  endpoints-dspark) export IMAGE_LABEL="$IMG_PREFILL_SRC|$IMG_DECODE_SRC+$(cut -d' ' -f1 $W/src/overlay-k31-prefill-dspark/SOURCE_COMMIT | cut -c1-12)|$(cut -d' ' -f1 $W/src/overlay-k31-decode-dspark/SOURCE_COMMIT | cut -c1-12)" ;;
esac
RUN_DIR=$W/runs/$(date -u +%Y%m%dT%H%MZ)_$LABEL; mkdir -p $RUN_DIR
python3 $DRV/render.py --config-key $CONFIG_KEY --srt-recipe $SRT_RECIPE --prefill-ips "$IP" --decode-ips "192.0.2.1 192.0.2.2" \
  --out $RUN_DIR/pd_plan.json --local-override $LOCAL_OVERRIDE --image-profile $IMAGE_PROFILE --synthetic-al $SYNTHETIC_AL
python3 $DRV/solo_plan.py --plan $RUN_DIR/pd_plan.json --out $RUN_DIR/plan.json --conc $CONC --spec $SPEC \
  --lmcache-gib $LMCACHE_GIB --numa-mode $NUMA_MODE --prefix-cache $PREFIX_CACHE --extra-inputs "$EXTRA_INPUTS" --duration $DURATION
# EXTRA_ENV="K=V K2=V2" (optional): added to the server's env.
[ -z "$EXTRA_ENV" ] || python3 -c "
import json,sys;p=json.load(open(sys.argv[1]));p['nodes'][0]['env'].update(kv.split('=',1) for kv in sys.argv[2].split())
json.dump(p,open(sys.argv[1],'w'),indent=1)" $RUN_DIR/plan.json "$EXTRA_ENV"
git -C $INFX_REPO log -1 --format='infx %H %s' > $RUN_DIR/SOURCES
[ "$IMAGE_PROFILE" = nightly1204 ] && git -C $ATOM_SRC_NIGHTLY log -1 --format='atom %H %s' >> $RUN_DIR/SOURCES
cp $LOCAL_OVERRIDE $RUN_DIR/local_override.yaml
printf 'PREFILL="%s"\nDECODE=""\n' "$RUNNER:$IP" > $RUN_DIR/TOPOLOGY
echo "bash $DRV/prep_node.sh prefill 0 $IMAGE_PROFILE && bash $DRV/serve.sh $RUN_DIR solo0 && export CLIENT=$CLIENT GSM8K_N=0 && bash $DRV/solo_arm.sh $RUN_DIR" \
  | $RUNNER_DIR/q $RUNNER solo-$(basename $RUN_DIR)
echo "launched $RUN_DIR"
