#!/bin/bash
# launch.sh <run_label>: from the login node. Renders the plan, queues prep+serve on every node's runner, then arm.sh on
# the first prefill. Topology from the caller: PREFILL="runner:ip runner:ip" DECODE="runner0:ip0 runner1:ip1".
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
source $INFX_REPO/benchmarks/check_env.sh
LABEL=$1
check_env_vars LABEL STAGGER_S SYNTHETIC_AL CONFIG_KEY SRT_RECIPE IMAGE_PROFILE LOCAL_OVERRIDE PREFILL DECODE PREWARM GSM8K_N GSM8K_MIN PREFILL_GATE CLIENT

case $IMAGE_PROFILE in
  nightly1204) export IMAGE_LABEL="$IMG_NIGHTLY_REF+atom@$(git -C $ATOM_SRC_NIGHTLY rev-parse --short=12 HEAD)"
    [ -z "$DECODE_ATOM_SRC" ] || IMAGE_LABEL="$IMAGE_LABEL|decode-atom@$(git -C $DECODE_ATOM_SRC rev-parse --short=12 HEAD)"
    [ -z "$PREFILL_ATOM_SRC" ] || IMAGE_LABEL="$IMAGE_LABEL|prefill-atom@$(git -C $PREFILL_ATOM_SRC rev-parse --short=12 HEAD)" ;;
  endpoints) export IMAGE_LABEL="$IMG_PREFILL_SRC|$IMG_DECODE_SRC" ;;
  endpoints-dspark) export IMAGE_LABEL="$IMG_PREFILL_SRC|$IMG_DECODE_SRC+$(cut -d' ' -f1 $W/src/overlay-k31-prefill-dspark/SOURCE_COMMIT | cut -c1-12)|$(cut -d' ' -f1 $W/src/overlay-k31-decode-dspark/SOURCE_COMMIT | cut -c1-12)" ;;
esac
RUN_DIR=$W/runs/$(date -u +%Y%m%dT%H%MZ)_$LABEL
mkdir -p $RUN_DIR
ips() { for e in $1; do printf '%s ' ${e##*:}; done; }
python3 $DRV/render.py --config-key $CONFIG_KEY --srt-recipe $SRT_RECIPE --prefill-ips "$(ips "$PREFILL")" --decode-ips "$(ips "$DECODE")" --out $RUN_DIR/plan.json --local-override $LOCAL_OVERRIDE --image-profile $IMAGE_PROFILE --synthetic-al $SYNTHETIC_AL
git -C $INFX_REPO log -1 --format='infx %H %s' > $RUN_DIR/SOURCES
git -C $INFX_REPO diff HEAD >> $RUN_DIR/SOURCES; git -C $INFX_REPO status --short >> $RUN_DIR/SOURCES
[ "$LOCAL_OVERRIDE" = none ] || cp $LOCAL_OVERRIDE $RUN_DIR/local_override.yaml
# PREFILL_OVERLAY (optional): an overlay dir whose mounts.env replaces the profile's prefill overlay.
[ -z "$PREFILL_OVERLAY" ] || echo "$PREFILL_OVERLAY" > $RUN_DIR/PREFILL_OVERLAY
[ -z "$PREFILL_GEMM" ] || echo "$PREFILL_GEMM" > $RUN_DIR/PREFILL_GEMM
[ -z "$PREFILL_MOE" ] || echo "$PREFILL_MOE" > $RUN_DIR/PREFILL_MOE
[ -z "$DECODE_AITER" ] || echo "$DECODE_AITER" > $RUN_DIR/DECODE_AITER
[ -z "$PREFILL_GEMM_BF16" ] || echo "$PREFILL_GEMM_BF16" > $RUN_DIR/PREFILL_GEMM_BF16
[ -z "$DECODE_GEMM" ] || echo "$DECODE_GEMM" > $RUN_DIR/DECODE_GEMM
# NIGHTLY_GEMM (optional, nightly1204): "role dir" pairs separated by commas, e.g. "prefill $W/src/gemm-k31-tp8dcp8-prefill,
# decode $W/src/gemm-k31-tp8dcp8-decode"; NIGHTLY_EXTRA_MOUNTS (optional): docker -v arguments separated by commas. See serve.sh.
[ -z "$NIGHTLY_GEMM" ] || echo "$NIGHTLY_GEMM" | tr ',' '\n' | sed 's/^ *//' > $RUN_DIR/NIGHTLY_GEMM
[ -z "$NIGHTLY_EXTRA_MOUNTS" ] || echo "$NIGHTLY_EXTRA_MOUNTS" | tr ',' '\n' | sed 's/^ *//' > $RUN_DIR/NIGHTLY_EXTRA_MOUNTS
# NIGHTLY_DECODE_MOUNTS (optional, nightly1204): the same, decode nodes only, e.g. "-v $W/ext/amd-kernels/amd_kernels:
# /opt/venv/lib/python3.12/site-packages/amd_kernels:ro" (ATOM_K3_AKR_MOE). Unset = no change. See serve.sh.
[ -z "$NIGHTLY_DECODE_MOUNTS" ] || { echo "$NIGHTLY_DECODE_MOUNTS" | tr ',' '\n' | sed 's/^ *//' > $RUN_DIR/NIGHTLY_DECODE_MOUNTS
  echo "decode mounts $(tr '\n' ' ' < $RUN_DIR/NIGHTLY_DECODE_MOUNTS)" >> $RUN_DIR/SOURCES; }
# NIGHTLY_AITER (optional, nightly1204): "role dir" pairs separated by commas, aiter overlays (make_aiter_overlay.sh), e.g.
# "prefill $W/src/aiter-qr-rs-ag". See serve.sh.
[ -z "$NIGHTLY_AITER" ] || echo "$NIGHTLY_AITER" | tr ',' '\n' | sed 's/^ *//' > $RUN_DIR/NIGHTLY_AITER
# DECODE_OVERLAY (optional): an ATOM decode overlay dir replacing the profile's; DECODE_EXTRA_AITER (optional): extra
# aiter overlay dirs (space separated), each mounts.env defining AITER_EXTRA_MOUNTS. See serve.sh.
[ -z "$DECODE_OVERLAY" ] || echo "$DECODE_OVERLAY" > $RUN_DIR/DECODE_OVERLAY
[ -z "$DECODE_EXTRA_AITER" ] || echo "$DECODE_EXTRA_AITER" | tr ' ' '\n' > $RUN_DIR/DECODE_EXTRA_AITER
[ "$IMAGE_PROFILE" = nightly1204 ] && git -C $ATOM_SRC_NIGHTLY log -1 --format='atom %H %s' >> $RUN_DIR/SOURCES
# DECODE_ATOM_SRC (optional, nightly1204): an ATOM tree for the decode nodes only (see serve.sh).
if [ -n "$DECODE_ATOM_SRC" ]; then
  [ "$IMAGE_PROFILE" = nightly1204 ] || { echo "DECODE_ATOM_SRC needs IMAGE_PROFILE=nightly1204"; exit 2; }
  echo "$DECODE_ATOM_SRC" > $RUN_DIR/DECODE_ATOM_SRC
  git -C $DECODE_ATOM_SRC log -1 --format='decode atom %H %s' >> $RUN_DIR/SOURCES
fi
# PREFILL_ATOM_SRC (optional, nightly1204): an ATOM tree for the prefill nodes only (see serve.sh).
if [ -n "$PREFILL_ATOM_SRC" ]; then
  [ "$IMAGE_PROFILE" = nightly1204 ] || { echo "PREFILL_ATOM_SRC needs IMAGE_PROFILE=nightly1204"; exit 2; }
  echo "$PREFILL_ATOM_SRC" > $RUN_DIR/PREFILL_ATOM_SRC
  git -C $PREFILL_ATOM_SRC log -1 --format='prefill atom %H %s' >> $RUN_DIR/SOURCES
fi
[ -z "$NIGHTLY_AITER" ] || { [ "$IMAGE_PROFILE" = nightly1204 ] || { echo "NIGHTLY_AITER needs IMAGE_PROFILE=nightly1204"; exit 2; }
  while read -r _r d; do echo "aiter overlay $_r $(cat $d/SOURCE_COMMIT)"; done < $RUN_DIR/NIGHTLY_AITER >> $RUN_DIR/SOURCES; }
printf 'PREFILL="%s"\nDECODE="%s"\n' "$PREFILL" "$DECODE" > $RUN_DIR/TOPOLOGY

i=0; for e in $PREFILL; do
  # PREFILL_PRE (optional): a command run on each prefill host after prep and before its server, e.g. CPU-tier services.
  echo "bash $DRV/prep_node.sh prefill $PREWARM $IMAGE_PROFILE && ${PREFILL_PRE:-:} && bash $DRV/serve.sh $RUN_DIR prefill$i" | $RUNNER_DIR/q ${e%%:*} serve-$(basename $RUN_DIR)
  i=$((i + 1)); done
i=0; for e in $DECODE; do
  echo "bash $DRV/prep_node.sh decode $PREWARM $IMAGE_PROFILE && sleep $((i * STAGGER_S)) && bash $DRV/serve.sh $RUN_DIR decode$i" | $RUNNER_DIR/q ${e%%:*} serve-$(basename $RUN_DIR)
  i=$((i + 1)); done
FIRST=${PREFILL%% *}
echo "export GSM8K_N=$GSM8K_N GSM8K_MIN=$GSM8K_MIN PREFILL_GATE=$PREFILL_GATE CLIENT=$CLIENT; bash $DRV/arm.sh $RUN_DIR" | $RUNNER_DIR/q ${FIRST%%:*} arm-$(basename $RUN_DIR)
echo "launched $RUN_DIR"
