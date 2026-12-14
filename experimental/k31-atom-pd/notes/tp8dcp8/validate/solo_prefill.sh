#!/bin/bash
# solo_prefill.sh <label>: from the login node. One TP8/DCP8 prefill as the profile's "solo-graphs" server
# (solo_prefill_plan.py) on runner $RUNNER (host ip $IP), then real-AL GSM8K, then prefill_profile_bench.py phases, then
# a VERDICT line and (unless KEEP_UP=1) the container is removed. Used by D2, D5, D6, D7, D8.
# Env: RUNNER IP (required); TREE (ATOM tree for the prefill, default src/atom-k31-tp8-prefill-r2; "base" = the tree
# 0146Z served); OVERRIDE (default the R2 override); GSM8K_N (400) GSM8K_MIN (0.98); SERVER_ENV "K=V ..." and
# SERVER_ARGS "FLAG=VALUE ..." (extra server env/argv); PHASES (default "warm profile"; any prefill_profile_bench.py
# phase list, run in order; an item "phase@K=V,K=V" adds env to that phase only, e.g. "long@LONG_CTX=600000"; results in
# bench/<n>/<phase>.json; PROF_CTX/LONG_CTX/... set for every phase pass through); TP8_GEMM (1 = the TP8 GEMM tables, default 1);
# AITER_OVERLAYS (space-separated aiter overlay dirs mounted on the server; each is checked against the image first).
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/validate/common.sh
LABEL=$1
for v in LABEL RUNNER IP; do [ -n "${!v}" ] || { echo "solo_prefill.sh: $v is required"; exit 2; }; done
TREE=${TREE:-$PREFILL_R2}; [ "$TREE" = base ] && TREE=$BASE_TREE
OVERRIDE=${OVERRIDE:-$R2_OVERRIDE}; GSM8K_N=${GSM8K_N:-400}; GSM8K_MIN=${GSM8K_MIN:-0.98}; PHASES=${PHASES:-warm profile}
export IMAGE_LABEL="$IMG_NIGHTLY_REF+prefill-atom@$(git -C $TREE rev-parse --short=12 HEAD)"
RUN_DIR=$W/runs/$(date -u +%Y%m%dT%H%MZ)_$LABEL; mkdir -p $RUN_DIR
python3 $DRV/render.py --config-key kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg --srt-recipe override_1p3d_tp8_c48 \
  --prefill-ips "$IP" --decode-ips "192.0.2.2 192.0.2.3" --out $RUN_DIR/pd_plan.json --local-override $OVERRIDE \
  --image-profile nightly1204 --synthetic-al off
ENVA=(); for kv in $SERVER_ENV; do ENVA+=("--env=$kv"); done
ARGA=(); for fa in $SERVER_ARGS; do ARGA+=("--arg=$fa"); done
python3 $VAL/solo_prefill_plan.py --plan $RUN_DIR/pd_plan.json --out $RUN_DIR/plan.json --real-al \
  --profile-dir /logs/torch_prof "${ENVA[@]}" "${ARGA[@]}"
PORT=$(python3 -c "import json;print(json.load(open('$RUN_DIR/plan.json'))['solo']['port'])")
echo "$TREE" > $RUN_DIR/PREFILL_ATOM_SRC
[ "${TP8_GEMM:-1}" = 1 ] && echo "prefill $W/src/gemm-k31-tp8dcp8-prefill" > $RUN_DIR/NIGHTLY_GEMM
for d in $AITER_OVERLAYS; do echo "prefill $d" >> $RUN_DIR/NIGHTLY_AITER; done
git -C $INFX_REPO log -1 --format='infx %H %s' > $RUN_DIR/SOURCES
git -C $TREE log -1 --format='prefill atom %H %s' >> $RUN_DIR/SOURCES
for d in $AITER_OVERLAYS; do echo "aiter overlay $(cat $d/SOURCE_COMMIT)" >> $RUN_DIR/SOURCES; done
cp $OVERRIDE $RUN_DIR/local_override.yaml
printf 'PREFILL="%s"\nDECODE=""\n' "$RUNNER:$IP" > $RUN_DIR/TOPOLOGY
printf 'SERVER_ENV=%q\nSERVER_ARGS=%q\nPHASES=%q\nGSM8K_N=%s\nGSM8K_MIN=%s\n' "$SERVER_ENV" "$SERVER_ARGS" "$PHASES" \
  "$GSM8K_N" "$GSM8K_MIN" > $RUN_DIR/VALIDATE_PARAMS
CHECK=":"; [ -z "$AITER_OVERLAYS" ] || CHECK="bash $DRV/check_overlay_base.sh $IMG_NIGHTLY $AITER_OVERLAYS"
PASS_ENV=""; for k in PROF_CTX PROF_REUSE LONG_CTX P1_N P1_CTX P1_CONC LOAD_CONC LOAD_S DEC_B DEC_CTX DEC_MAX; do
  [ -z "${!k}" ] || PASS_ENV="$PASS_ENV $k=${!k}"; done
cat <<CMD | $RUNNER_DIR/q $RUNNER solo-prefill-$(basename $RUN_DIR)
set -o pipefail
source $VAL/common.sh
bash $DRV/prep_node.sh prefill 0 nightly1204 && $CHECK && bash $DRV/serve.sh $RUN_DIR solo0 || { verdict $RUN_DIR $LABEL FAIL "prep/serve"; exit 1; }
CLIENT=0 GSM8K_N=$GSM8K_N bash $DRV/solo_arm.sh $RUN_DIR || verdict $RUN_DIR $LABEL FAIL "solo_arm exit \$?"
acc=\$(gsm8k_acc $RUN_DIR)
i=0; for item in $PHASES; do i=\$((i + 1)); ph=\${item%%@*}; xe=""; [ "\$item" = "\$ph" ] || xe=\$(echo "\${item#*@}" | tr ',' ' ')
  env $PASS_ENV \$xe python3 $DRV/ppbench/prefill_profile_bench.py localhost:$PORT $RUN_DIR/bench/\$i \$ph > $RUN_DIR/bench_\${i}_\$ph.log 2>&1 || echo "phase \$item failed" >> $RUN_DIR/arm.log; done
if [ "$GSM8K_N" = 0 ]; then verdict $RUN_DIR $LABEL INFO "no GSM8K"
elif python3 -c "import sys; sys.exit(0 if float('\${acc:-0}') >= $GSM8K_MIN else 1)"; then verdict $RUN_DIR $LABEL PASS "gsm8k \$acc >= $GSM8K_MIN"
else verdict $RUN_DIR $LABEL FAIL "gsm8k \${acc:-none} < $GSM8K_MIN"; fi
grep -aE "Traceback|mono decode off|untuned" $RUN_DIR/solo0/server.log | sort | uniq -c | sort -rn | head -20 > $RUN_DIR/server_grep.txt || true
[ "${KEEP_UP:-0}" = 1 ] || { docker rm -f $CPREFIX-solo0 >/dev/null 2>&1; docker run --rm -v $RUN_DIR:/r --entrypoint chown $IMG_NIGHTLY -R \$(id -u):\$(id -g) /r; }
CMD
echo "launched $RUN_DIR"
