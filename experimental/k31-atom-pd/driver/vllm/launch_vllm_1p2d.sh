#!/bin/bash
# launch_vllm_1p2d.sh [label]: from the login node, detached. Reproduces InferenceX's vLLM Kimi-K3.1-Pro FP4 AgentX C=64
# point (override_1p2d_c64: 1P TP8/DCP8/EP8 + 2D TP8/DCP8, MoRI-IO P/D, UMBP CPU tier on P and D, DSpark K=4 with
# synthetic AL 3.363, vllm-router kv_aware) on Spur, with a torch-profiler window 25 min into the measured hour.
#   PREFILL="b0:10.245.151.168" DECODE="s0:10.245.148.78 s1:10.245.158.53" [OVERRIDE=...] [CLIENT=0] [PROFILE=0]
#   bash driver/vllm/launch_vllm_1p2d.sh [k31-vllm-c64-repro]
# Queues: per node  prep_vllm_node.sh && serve_vllm_node.sh (head: UMBP master + pool + router + prefill; decodes: pool
# + decode), arm_vllm.sh on the head (readiness, smoke, AgentX client), snapshot_loop_vllm.sh and
# profile_trigger_vllm.sh on decode0's runner. Stop with driver/vllm/stop_vllm.sh <run_dir>.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/vllm/vllm.env
LABEL=${1:-k31-vllm-c64-repro}
PREFILL=${PREFILL:-b0:10.245.151.168}
DECODE=${DECODE:-s0:10.245.148.78 s1:10.245.158.53}
OVERRIDE=${OVERRIDE:-$W/overrides/vllm-1p2d-c64-repro.yaml}
RUN_DIR=$W/runs/$(date -u +%Y%m%dT%H%MZ)_$LABEL
mkdir -p $RUN_DIR
python3 $VDRV/render_vllm.py --prefill "$PREFILL" --decodes "$DECODE" --override $OVERRIDE --out $RUN_DIR/plan.json
# Every arg/env against what the reference run launched; anything but same/spur/kit stops the launch.
python3 $VDRV/compare_reference.py $RUN_DIR/plan.json $VLLM_REF $RUN_DIR/recipe_vs_kit.md > $RUN_DIR/recipe_vs_kit.log
if grep -qE '\| (DIFF|missing|extra) \|' $RUN_DIR/recipe_vs_kit.md; then
  echo "launch_vllm_1p2d.sh: plan differs from the reference beyond site/kit items:"; grep -E '\| (DIFF|missing|extra) \|' $RUN_DIR/recipe_vs_kit.md; exit 2
fi
cp $OVERRIDE $RUN_DIR/local_override.yaml
{ echo "image $VLLM_IMG_REF"; echo "recipe $VLLM_RECIPE:$VLLM_OVERRIDE_KEY (InferenceX 95e548ee4)"
  git -C $INFX_REPO log -1 --format='client infx %H %s'; git -C $W log -1 --format='kit %H %s'; } > $RUN_DIR/SOURCES
printf 'PREFILL="%s"\nDECODE="%s"\n' "$PREFILL" "$DECODE" > $RUN_DIR/TOPOLOGY

i=0; for e in $PREFILL $DECODE; do
  NODE=$([ $i = 0 ] && echo prefill0 || echo decode$((i - 1)))
  echo "bash $VDRV/prep_vllm_node.sh && bash $VDRV/serve_vllm_node.sh $RUN_DIR $NODE" | $RUNNER_DIR/q ${e%%:*} serve-$(basename $RUN_DIR)
  i=$((i + 1)); done
echo "CLIENT=${CLIENT:-1} bash $VDRV/arm_vllm.sh $RUN_DIR" | $RUNNER_DIR/q ${PREFILL%%:*} arm-$(basename $RUN_DIR)
FIRST=${DECODE%% *}
if [ "${CLIENT:-1}" = 1 ]; then
  echo "bash $VDRV/snapshot_loop_vllm.sh $RUN_DIR ${SNAP_S:-600}" | $RUNNER_DIR/q ${FIRST%%:*} snapshot-$(basename $RUN_DIR)
  [ "${PROFILE:-1}" = 1 ] && echo "bash $VDRV/profile_trigger_vllm.sh $RUN_DIR" | $RUNNER_DIR/q ${FIRST%%:*} profile-$(basename $RUN_DIR)
fi
echo "launched $RUN_DIR"
