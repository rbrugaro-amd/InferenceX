#!/bin/bash
# arm.sh <run_dir>: on the first prefill host. Waits for every server, starts atomesh, smoke-tests the P/D path,
# gates on the prefill probe and GSM8K, then runs InferenceX's AgentX client (python3 -m infx.bench agentic).
set -eo pipefail
source "$SITE_ENV"
source $INFX_REPO/benchmarks/check_env.sh
RUN_DIR=$1
check_env_vars RUN_DIR GSM8K_N GSM8K_MIN PREFILL_GATE CLIENT
PLAN=$RUN_DIR/plan.json
say() { echo "$(date -u +%T) arm: $*" | tee -a $RUN_DIR/arm.log; }
jq_() { python3 -c "import json,sys;p=json.load(open('$PLAN'));print($1)"; }
SERVED=$(jq_ "p['served_model_name']")
IMAGE=$(jq_ "p['image']")
export SERVED_MODEL_NAME=$SERVED

say "waiting for servers ($(jq_ "' '.join(n['name'] for n in p['nodes'])"))"
for NODE in $(jq_ "' '.join(n['name'] for n in p['nodes'])"); do
  READY=$(jq_ "[n['ready'] for n in p['nodes'] if n['name']=='$NODE'][0]")
  L=$RUN_DIR/$NODE/server.log; t0=$(date +%s)
  until grep -aq "$READY" $L 2>/dev/null || grep -aqE 'Traceback|died unexpectedly' $L 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 3600 ]; do sleep 15; done
  if ! grep -aq "$READY" $L; then
    say "FATAL: $NODE not ready: $(grep -aE 'Error|Traceback' $L | tail -3 | cut -c1-240 | tr '\n' ' ')"; exit 1
  fi
  say "$NODE ready (waited $(( $(date +%s) - t0 )) s)"
done

mkdir -p $RUN_DIR/router
docker rm -f $CPREFIX-router >/dev/null 2>&1 || true
mapfile -t RARGV < <(jq_ "'\n'.join(p['router'])")
# nofile: the image default soft limit (1024) runs out at C=512 (a client socket + a backend socket per request).
docker run -d --name $CPREFIX-router --network host --ulimit nofile=1048576:1048576 $DATA_MOUNTS -v $RUN_DIR/router:/logs \
  --entrypoint bash $IMAGE -c "exec \"\$@\" > /logs/router.log 2>&1" router "${RARGV[@]}" >/dev/null
for i in $(seq 60); do curl -s -m 5 localhost:$ROUTER_PORT/health >/dev/null 2>&1 && break; sleep 5; done
curl -s -m 5 localhost:$ROUTER_PORT/health >/dev/null 2>&1 || { say "FATAL: router not healthy: $(tail -1 $RUN_DIR/router/router.log | cut -c1-200)"; exit 5; }
say "router up"

chat() { curl -s -m 600 localhost:$ROUTER_PORT/v1/chat/completions -H 'Content-Type: application/json' -H "X-Session-ID: smoke-$1" \
  -d "{\"model\":\"$SERVED\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Answer with the number only.\"}],\"max_tokens\":$2,\"temperature\":0$3}"; }
for i in 1 2 3 4; do
  out=$(chat $i 64 "")
  say "smoke $i (thinking off): $(echo "$out" | python3 -c 'import json,sys;d=json.load(sys.stdin);print(repr(d["choices"][0]["message"]["content"][:80]))' 2>&1 | head -c 200)"
done
out=$(chat 9 2048 ',"chat_template_kwargs":{"thinking":true}')
say "smoke thinking on: $(echo "$out" | python3 -c 'import json,sys;d=json.load(sys.stdin);m=d["choices"][0]["message"];print(len(m.get("reasoning_content") or ""), "reasoning chars;", repr((m["content"] or "")[:80]))' 2>&1 | head -c 240)"

if [ "$PREFILL_GATE" = 1 ]; then
  for NODE in $(jq_ "' '.join(n['name'] for n in p['nodes'] if n['role']=='prefill')"); do
    IP=$(jq_ "[n['ip'] for n in p['nodes'] if n['name']=='$NODE'][0]")
    STALLPROBE_SCALE=2 timeout 900 python3 $DRV/tools/stallprobe.py $IP:$PREFILL_PORT $RUN_DIR/$NODE/server.log $RUN_DIR/gate_$NODE.json > $RUN_DIR/gate_$NODE.log 2>&1 || true
    say "prefill gate $NODE: $(grep RESULT $RUN_DIR/gate_$NODE.log || echo 'no result')"
    grep -q 'RESULT PASS' $RUN_DIR/gate_$NODE.log || { say "FATAL: prefill gate failed on $NODE"; exit 4; }
  done
fi

# Synthetic acceptance replaces the generated text, so accuracy cannot be measured; the run gates on the probes only.
if [ "$GSM8K_N" != 0 ] && [ "$(jq_ "p.get('synthetic_al')")" != None ]; then say "gsm8k skipped: synthetic AL $(jq_ "p['synthetic_al']")"; GSM8K_N=0; fi
if [ "$GSM8K_N" != 0 ]; then
  docker run --rm --network host $DATA_MOUNTS -e SERVED_MODEL_NAME=$SERVED -e GSM8K_DIR=$GSM8K_DIR --entrypoint python3 $IMAGE \
    $DRV/tools/gsm8k.py localhost:$ROUTER_PORT $GSM8K_N $RUN_DIR/gsm8k.json > $RUN_DIR/gsm8k.log 2>&1 || true
  ACC=$(grep -oE 'greedy: [0-9.]+' $RUN_DIR/gsm8k.log | awk '{print $2}')
  say "gsm8k: $(tail -1 $RUN_DIR/gsm8k.log)"
  if [ -z "$ACC" ] || awk -v a="$ACC" -v m="$GSM8K_MIN" 'BEGIN{exit !(a<m)}'; then say "FATAL: gsm8k ${ACC:-none} < $GSM8K_MIN"; exit 3; fi
fi

[ "$CLIENT" = 1 ] || { say "CLIENT=0: servers left up for inspection"; exit 0; }
EXP=$(python3 -c "import json;print(json.load(open('$PLAN'))['recipe'])")
mkdir -p $RUN_DIR/results $NODE_SCRATCH/agentx-runtime $HF_HOME_DIR $NODE_SCRATCH/tmp
# aiperf copies the dataset mmap to $TMPDIR; node root disks (/tmp) fill up (162 at 100% on 2026-12-11)
export TMPDIR=$NODE_SCRATCH/tmp
say "client: AgentX C$(jq_ "p['conc']") 3600 s -> $RUN_DIR/results"
(
  set -a
  eval "$(python3 -c "
import json,shlex
for k,v in json.load(open('$PLAN'))['client_env'].items(): print(f'{k}={shlex.quote(v)}')
")"
  RESULT_DIR=$RUN_DIR/results RESULT_FILENAME=$EXP AGENTIC_OUTPUT_DIR=$RUN_DIR/results
  AIPERF_RUNTIME_DIR=$NODE_SCRATCH/agentx-runtime HF_HOME=$HF_HOME_DIR
  set +a
  cd $INFX_REPO && bash benchmarks/srt_agentic.sh
) > $RUN_DIR/client.log 2>&1 && rc=0 || rc=$?
say "client exit $rc; results in $RUN_DIR/results"
exit $rc
