#!/bin/bash
# run_matrix.sh <matrix file> <label>: standalone single-node decode step-time bench for ATOM v2 (runs ON the node).
#
# README
#   One aggregated TP8/DCP8 server per arm, built from the DECODE role of the InferenceX recipe point
#   (render.py, CONFIG_KEY / SRT_RECIPE below, SYNTHETIC_AL=off: real verification) by decode_plan.py; arms run one
#   after another on this node. Per arm: prep (idle GPUs, image) -> serve ($DRV/serve.sh, extra mounts through a
#   per-arm SITE_ENV) -> ready -> smoke -> GSM8K (GSM8K_N, default 0) -> prefill the AgentX-like prompts once ->
#   an untimed warm decode -> for each B: B requests decoding together, a WIN s window, step time from the server's
#   [STEP-PROF]/[FWD-PROF] lines and the client's chunk clusters, AL from [MTP Stats Interval] -> optional profiler
#   windows (PROF_BS) -> teardown. Output: $RUNS_DIR/<UTC>_dbench-<label>/ with pd_plan.json, matrix.tsv,
#   matrix.log, compare.txt and one arm<NN>_<name>/ per arm (plan.json, plan_diff.txt, dbench0/server.log,
#   bench/b<B>.json, summary.txt).
#
#   Queue it (from the login node; the queue only carries the text, so knobs go on the command line):
#     B=/home/rbrugaro/code/InferenceX-k31v2/experimental/k31-atom/bench/decode
#     export SITE_ENV=/home/rbrugaro/code/InferenceX-k31v2/experimental/k31-atom/driver/sites/spur.env; source $SITE_ENV
#     echo "bash $B/run_matrix.sh $B/matrix_example.tsv hipq" | $DRV/q <role> dbench-hipq
#     echo "ARMS='r13 d1b' BS='12 16' GSM8K_N=200 bash $B/run_matrix.sh $B/matrix_example.tsv quick" | $DRV/q <role> dbench-quick
#   Fed directly ($DRV/q <role> <name> < run_matrix.sh) it runs matrix_example.tsv with label "dbench".
#   Watch: tail -f $RUNNER_DIR/logs/<role>-<name>.log; results: report.py compare --base r13 <run_dir> [<run_dir> ...].
#
#   Matrix: one arm a line, "name | atom_src | env | bs | prof_bs" (see decode_plan.py; "-" = none/default).
#   Knobs (defaults): IMAGE, CONFIG_KEY, SRT_RECIPE, LOCAL_OVERRIDE=none, BS="8 11 12 15 16 19 20 24", ARMS (names to
#   run, default all), CONNECTOR=drop|keep, MAX_SEQS=24, MNBT=16384 (8192 corrupts long-context prefill on ATOM standalone), STEP_PROFILE=1, PROMPTS, PWARM_CONC=4, WIN=12,
#   PROMPTS_DIR (optional: each B decodes PROMPTS_DIR/prompts_b<B>.json, e.g. realistic context mixes),
#   SETTLE=2, COOL=5, MAX_TOKENS=8192, TEMP=none (AgentX's default sampling), REPS=1 (passes over BS, interleaved),
#   PROF_WIN=2, GSM8K_N=0, GSM8K_MIN=0, PREWARM=0 (1: cat the weights into page cache before the first arm),
#   READY_TIMEOUT=2700, EXTRA_MOUNTS="-v host:ctr:ro ..." (every arm; e.g. an aiter overlay over
#   /app/aiter-test/aiter/<file>, amd_kernels over /opt/venv/lib/python3.12/site-packages/amd_kernels), BASE (compare).
#   Time: ~6-7 min server start a warm-page-cache arm (~15 min for a cold first one), ~2.5 min prompt prefill (24 x
#   100-140K), ~22 s a B: ~12.5 min an arm with the default 8 B.
set -eo pipefail
source "$SITE_ENV"
source $INFX_REPO/benchmarks/check_env.sh
BENCH=${BENCH:-$(cd $DRV/../bench/decode && pwd)}
MATRIX=${1:-${MATRIX:-$BENCH/matrix_example.tsv}}
LABEL=${2:-${LABEL:-dbench}}
IMAGE=${IMAGE:-rocm/mlperf-inference:infx-k31-atom-nightly_202612131458-rocm10.0-24ef11d78}
CONFIG_KEY=${CONFIG_KEY:-kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg}
SRT_RECIPE=${SRT_RECIPE:-override_1p2d_tp8dcp8_c64}
LOCAL_OVERRIDE=${LOCAL_OVERRIDE:-none}
BS_DEFAULT=${BS:-8 11 12 15 16 19 20 24}
CONNECTOR=${CONNECTOR:-drop}; MAX_SEQS=${MAX_SEQS:-24}; MNBT=${MNBT:-16384}; STEP_PROFILE=${STEP_PROFILE:-1}
PROMPTS=${PROMPTS:-/shared_nfs/rbrugaro/infx_k31_atom/runs/k2bw/agentx_prompts.json}
PWARM_CONC=${PWARM_CONC:-4}; WIN=${WIN:-12}; SETTLE=${SETTLE:-2}; COOL=${COOL:-5}; MAX_TOKENS=${MAX_TOKENS:-8192}
TEMP=${TEMP:-none}; REPS=${REPS:-1}; PROF_WIN=${PROF_WIN:-2}; GSM8K_N=${GSM8K_N:-0}; GSM8K_MIN=${GSM8K_MIN:-0}
PREWARM=${PREWARM:-0}; READY_TIMEOUT=${READY_TIMEOUT:-2700}; EXTRA_MOUNTS=${EXTRA_MOUNTS:-}; ARMS=${ARMS:-}
check_env_vars MATRIX LABEL IMAGE CONFIG_KEY SRT_RECIPE PROMPTS
[ -f "$MATRIX" ] || { echo "run_matrix: no matrix $MATRIX"; exit 2; }
[ -f "$PROMPTS" ] || { echo "run_matrix: no prompts $PROMPTS"; exit 2; }

RUN=$RUNS_DIR/$(date -u +%Y%m%dT%H%MZ)_dbench-$LABEL
mkdir -p $RUN
say() { echo "$(date -u +%T) dbench: $*" | tee -a $RUN/matrix.log; }
NAME_C=$CPREFIX-dbench0
MYIP=$(ip -4 -br addr show $NIC | awk '{print $3}' | cut -d/ -f1)
U=$(id -u):$(id -g)
cleanup() {
  docker rm -f $NAME_C >/dev/null 2>&1 || true
  docker run --rm -v $RUN:/r --entrypoint chown $IMAGE -R $U /r >/dev/null 2>&1 || true
}
trap cleanup EXIT

cp $MATRIX $RUN/matrix.tsv
mapfile -t LINES < <(python3 -I $BENCH/decode_plan.py matrix $MATRIX)
say "run $RUN on $(hostname) ($MYIP), ${#LINES[@]} arms in $MATRIX, ARMS='${ARMS:-all}', image $IMAGE"
{ echo "host $(hostname) $MYIP job ${SLURM_JOB_ID:-?}"; echo "image $IMAGE"
  git -C $INFX_REPO log -1 --format='infx %H %s'; git -C $BENCH log -1 --format='bench %H %s' -- . 2>/dev/null
  git -C $BENCH status --short -- . 2>/dev/null | sed 's/^/bench dirty: /'
  env | grep -E '^(BS|CONNECTOR|MAX_SEQS|MNBT|STEP_PROFILE|PROMPTS|PWARM_CONC|WIN|SETTLE|COOL|MAX_TOKENS|TEMP|REPS|PROF_WIN|GSM8K_N|EXTRA_MOUNTS|ARMS|LOCAL_OVERRIDE)=' || true
} > $RUN/SOURCES

# The recipe point's plan with this host as decode0; placeholders for the prefill and decode1 (never started).
RENDER_ARGS=(--config-key $CONFIG_KEY --srt-recipe $SRT_RECIPE --prefill-ips 192.0.2.1 --decode-ips "$MYIP 192.0.2.3"
  --out $RUN/pd_plan.json --local-override $LOCAL_OVERRIDE --image "$IMAGE" --synthetic-al off)
if python3 -I -c 'import yaml' 2>/dev/null; then
  python3 -I $DRV/render.py "${RENDER_ARGS[@]}" | tee -a $RUN/matrix.log
else  # no pyyaml on the host: render inside the image
  docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull -q "$IMAGE"
  docker run --rm --network host $DATA_MOUNTS -v $RUN:$RUN $(for v in INFX_REPO MODEL_PATH MODEL_MAP HANDSHAKE_PORT \
    PREFILL_PORT DECODE_PORT ROUTER_PORT DP_MASTER_PORT DP_BASE_PORT RUNNER_LABEL; do printf -- '-e %s ' $v; done) \
    --entrypoint python3 "$IMAGE" -I $DRV/render.py "${RENDER_ARGS[@]}" | tee -a $RUN/matrix.log
fi
[ "$LOCAL_OVERRIDE" = none ] || cp $LOCAL_OVERRIDE $RUN/local_override.yaml
SERVED=$(python3 -c "import json;print(json.load(open('$RUN/pd_plan.json'))['served_model_name'])")
EP=localhost:$DECODE_PORT

wait_ready() {  # <arm_dir>: 0 when the server is up
  local L=$1/dbench0/server.log t0=$(date +%s)
  while true; do
    grep -aq "ready to accept" $L 2>/dev/null && return 0
    if grep -aqE 'Traceback|died unexpectedly' $L 2>/dev/null || [ "$(docker inspect -f '{{.State.Running}}' $NAME_C 2>/dev/null)" != true ]; then
      say "server failed: $(grep -aE 'Error|Traceback' $L 2>/dev/null | tail -3 | cut -c1-240 | tr '\n' ' ')"; return 1
    fi
    [ $(( $(date +%s) - t0 )) -lt $READY_TIMEOUT ] || { say "server not ready in $READY_TIMEOUT s"; return 1; }
    sleep 10
  done
}

run_arm() {  # <n> <name> <atom_src> <env> <bs> <prof_bs>
  local N=$1 NAME=$2 SRC=$3 AENV=$4 ABS=$5 APROF=$6 AD b rep t0 out maxb
  AD=$RUN/arm$(printf %02d $N)_$NAME; mkdir -p $AD/bench
  [ "$ABS" = - ] && ABS=$BS_DEFAULT
  [ "$APROF" = - ] && APROF=""
  [ "$AENV" = - ] && AENV=""
  python3 -I $BENCH/decode_plan.py plan --pd-plan $RUN/pd_plan.json --out $AD/plan.json --name $NAME --atom-src $SRC \
    --env "$AENV" --connector $CONNECTOR --max-num-seqs $MAX_SEQS --mnbt $MNBT --step-profile $STEP_PROFILE \
    > $AD/plan_diff.txt 2>&1 || { say "$NAME: plan failed: $(tail -1 $AD/plan_diff.txt)"; return 1; }
  local K MOUNTS
  K=$(python3 -c "import json;print(json.load(open('$AD/plan.json'))['bench']['num_speculative_tokens'])")
  MOUNTS=$(python3 -c "import json;print(' '.join('-v '+m for m in json.load(open('$AD/plan.json'))['bench']['mounts']))")
  printf 'source %s\nexport SITE_DOCKER_ARGS="$SITE_DOCKER_ARGS %s %s"\n' "$SITE_ENV" "$MOUNTS" "$EXTRA_MOUNTS" > $AD/site.env
  { echo "arm $NAME src $SRC env '$AENV' bs '$ABS' prof '$APROF' mounts '$MOUNTS $EXTRA_MOUNTS'"
    if [ "$SRC" != image ]; then git -C $SRC log -1 --format='atom %H %s'; git -C $SRC status --short | sed 's/^/atom dirty: /'; fi
  } > $AD/SOURCES 2>&1
  say "$NAME: $(head -1 $AD/plan_diff.txt); bs '$ABS' prof '$APROF'"

  t0=$(date +%s)
  # Idle GPUs (the previous arm's container may still be releasing VRAM).
  for i in 1 2 3 4 5 6; do bash $DRV/prep_node.sh $IMAGE $([ $RAN = 0 ] && echo $PREWARM || echo 0) > $AD/prep.log 2>&1 && break; sleep 20; done
  grep -q "prep_node: OK" $AD/prep.log || { say "$NAME: prep failed: $(tail -2 $AD/prep.log | tr '\n' ' ')"; return 1; }
  SITE_ENV=$AD/site.env bash $DRV/serve.sh $AD dbench0 > $AD/serve.log 2>&1 || { say "$NAME: serve failed: $(tail -2 $AD/serve.log | tr '\n' ' ')"; return 1; }
  wait_ready $AD || return 1
  say "$NAME: ready after $(( $(date +%s) - t0 )) s"
  out=$(curl -s -m 300 $EP/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED\",\"prompt\":\"Question: What is 17*23?\\nAnswer:\",\"max_tokens\":16,\"temperature\":0}")
  say "$NAME: smoke $(echo "$out" | python3 -c 'import json,sys;print(repr(json.load(sys.stdin)["choices"][0]["text"][:60]))' 2>&1 | head -c 160)"

  if [ "$GSM8K_N" != 0 ]; then
    docker run --rm --network host $DATA_MOUNTS -v $AD:$AD -e SERVED_MODEL_NAME="$SERVED" -e GSM8K_DIR=$GSM8K_DIR \
      --entrypoint python3 $IMAGE $DRV/tools/gsm8k.py $EP $GSM8K_N $AD/gsm8k.json > $AD/gsm8k.log 2>&1 || true
    local ACC; ACC=$(grep -oE 'greedy: [0-9.]+' $AD/gsm8k.log | awk '{print $2}')
    say "$NAME: $(tail -1 $AD/gsm8k.log)"
    if [ -z "$ACC" ] || awk -v a="$ACC" -v m="$GSM8K_MIN" 'BEGIN{exit !(a<m)}'; then say "$NAME: FATAL gsm8k ${ACC:-none} < $GSM8K_MIN"; return 1; fi
  fi

  if [ -n "${PROBE:-}" ]; then  # e.g. PROBE=$BENCH/lp_probe.py: <ep> <model> <out.json>, before the prompts are prefilled
    python3 -I $PROBE $EP "$SERVED" $AD/probe.json > $AD/probe.log 2>&1 || true; say "$NAME: probe $(tail -1 $AD/probe.log)"
  fi

  local D="python3 -I $BENCH/decode_bench.py"
  maxb=$(printf '%s\n' $ABS $APROF | sort -n | tail -1)
  local COMMON=(--ep $EP --model "$SERVED" --prompts $PROMPTS)
  local DEC=(--log $AD/dbench0/server.log --k $K --settle $SETTLE --max-tokens $MAX_TOKENS --temp $TEMP)
  t0=$(date +%s)
  $D pwarm "${COMMON[@]}" --n $maxb --conc $PWARM_CONC --out $AD/bench/pwarm.json > $AD/bench_pwarm.log 2>&1 \
    || { say "$NAME: pwarm failed: $(tail -2 $AD/bench_pwarm.log | tr '\n' ' ')"; return 1; }
  say "$NAME: $(tail -1 $AD/bench_pwarm.log | cut -c1-200)"
  $D decode "${COMMON[@]}" "${DEC[@]}" --b $maxb --win 5 --out $AD/bench/dwarm.json > $AD/bench_dwarm.log 2>&1 \
    || say "$NAME: warm decode failed: $(tail -1 $AD/bench_dwarm.log)"
  # TEMPS="none 0" (optional): every B once per temperature (tags b<B>_t<temp>); unset = TEMP only, tags b<B>.
  local temps=${TEMPS:-$TEMP} tmp
  for rep in $(seq $REPS); do
    for tmp in $temps; do
    for b in $ABS; do
      sleep $COOL
      local tag=b$b; [ $REPS = 1 ] || tag=r${rep}_b$b
      [ -z "$TEMPS" ] || tag=${tag}_t$tmp
      $D decode "${COMMON[@]}" "${DEC[@]}" ${PROMPTS_DIR:+--prompts $PROMPTS_DIR/prompts_b$b.json} --temp $tmp --b $b --win $WIN --out $AD/bench/$tag.json > $AD/bench_$tag.log 2>&1 \
        || say "$NAME: B=$b failed: $(tail -1 $AD/bench_$tag.log | cut -c1-200)"
      say "$NAME: T=$tmp $(grep -a '^B=' $AD/bench_$tag.log | tail -1 | cut -c1-260)"
    done
    done
  done
  # COLD_B (optional): B requests on prompts the pwarm did not prefill (offset = max B), so they prefill
  # from scratch (no prefix-cache / state-image hit) and then decode; tag cold_b<B>_t<temp>.
  if [ -n "${COLD_B:-}" ]; then
    for tmp in ${COLD_TEMPS:-none}; do
      sleep $COOL
      $D decode "${COMMON[@]}" "${DEC[@]}" --temp $tmp --b $COLD_B --win $WIN --prompt-offset $maxb \
        --out $AD/bench/cold_b${COLD_B}_t$tmp.json > $AD/bench_cold_t$tmp.log 2>&1 || say "$NAME: cold B=$COLD_B failed"
      say "$NAME: COLD T=$tmp $(grep -a '^B=' $AD/bench_cold_t$tmp.log | tail -1 | cut -c1-260)"
      maxb=$((maxb + COLD_B))  # the next cold pass takes fresh prompts again
    done
  fi
  for b in $APROF; do
    sleep $COOL
    $D decode "${COMMON[@]}" "${DEC[@]}" ${PROMPTS_DIR:+--prompts $PROMPTS_DIR/prompts_b$b.json} --b $b --prof-win $PROF_WIN --out $AD/bench/prof_b$b.json > $AD/bench_prof_b$b.log 2>&1 \
      || say "$NAME: profile B=$b failed: $(tail -1 $AD/bench_prof_b$b.log | cut -c1-200)"
    say "$NAME: profile B=$b -> $AD/dbench0/torch_prof"
  done
  say "$NAME: bench took $(( $(date +%s) - t0 )) s"
  { grep -aE "Traceback|gave up|ERROR" $AD/dbench0/server.log | head -5
    grep -a "ATOM_HIGH_PRIORITY_COMPUTE_STREAM\|GPU_MAX_HW_QUEUES" $AD/dbench0/server.log | head -3; } > $AD/server_grep.txt || true
  python3 -I $BENCH/report.py arm $AD > /dev/null 2>&1 || true
  return 0
}

n=0; RAN=0
for line in "${LINES[@]}"; do
  IFS=$'\t' read -r NAME SRC AENV ABS APROF <<< "$line"
  n=$((n + 1))
  if [ -n "$ARMS" ] && [[ " $ARMS " != *" $NAME "* ]]; then continue; fi
  ta=$(date +%s)
  run_arm $n "$NAME" "$SRC" "$AENV" "$ABS" "$APROF" && say "$NAME: done in $(( $(date +%s) - ta )) s" \
    || say "$NAME: FAILED after $(( $(date +%s) - ta )) s"
  RAN=$((RAN + 1))
  docker rm -f $NAME_C >/dev/null 2>&1 || true
done

python3 -I $BENCH/report.py compare ${BASE:+--base $BASE} $RUN > $RUN/compare.txt 2>&1 || true
python3 -I $BENCH/report.py compare --src client ${BASE:+--base $BASE} $RUN > $RUN/compare_client.txt 2>&1 || true
cat $RUN/compare.txt | tee -a $RUN/matrix.log
say "done: $RUN"
