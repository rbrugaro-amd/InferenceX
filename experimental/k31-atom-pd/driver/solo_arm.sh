#!/bin/bash
# solo_arm.sh <run_dir>: on the solo node after serve.sh. Waits for the server, smoke-tests it, runs the prefill stall gate,
# starts diag.sh, then runs InferenceX's AgentX client straight at the server.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
source $INFX_REPO/benchmarks/check_env.sh
RUN_DIR=$1
check_env_vars RUN_DIR CLIENT GSM8K_N
PLAN=$RUN_DIR/plan.json
say() { echo "$(date -u +%T) solo: $*" | tee -a $RUN_DIR/arm.log; }
jq_() { python3 -c "import json;p=json.load(open('$PLAN'));print($1)"; }
PORT=$(jq_ "p['solo']['port']"); HOST=$(jq_ "p['solo']['host']"); FRONT=$(jq_ "p['solo']['front']")
export SERVED_MODEL_NAME=$(jq_ "p['served_model_name']")
for NODE in $(jq_ "' '.join(n['name'] for n in p['nodes'] if n['name'] != '$FRONT')"); do
  READY=$(jq_ "[n['ready'] for n in p['nodes'] if n['name']=='$NODE'][0]"); LN=$RUN_DIR/$NODE/server.log; t0=$(date +%s)
  until grep -aq "$READY" $LN 2>/dev/null || grep -aqE 'Traceback|died unexpectedly' $LN 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 3600 ]; do sleep 15; done
  grep -aq "$READY" $LN || { say "FATAL: $NODE not ready: $(grep -aE 'Error' $LN | tail -2 | cut -c1-240 | tr '\n' ' ')"; exit 1; }
  say "$NODE ready"
done
L=$RUN_DIR/$FRONT/server.log; t0=$(date +%s)
until grep -aq 'ready to accept' $L 2>/dev/null || grep -aqE 'Traceback|died unexpectedly' $L 2>/dev/null || [ $(( $(date +%s) - t0 )) -gt 3600 ]; do sleep 15; done
grep -aq 'ready to accept' $L || { say "FATAL: server not ready: $(grep -aE 'Error' $L | tail -2 | cut -c1-240 | tr '\n' ' ')"; exit 1; }
say "ready after $(( $(date +%s) - t0 )) s"
# The engine logs "ready" just before uvicorn binds the port.
for i in $(seq 60); do curl -s -m 5 -o /dev/null $HOST:$PORT/health && break; sleep 2; done
( exec bash $DRV/diag.sh $RUN_DIR $FRONT $CPREFIX-$FRONT ) > $RUN_DIR/$FRONT/diag.out 2>&1 &
out=$(curl -s -m 600 $HOST:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
  -d "{\"model\":\"$SERVED_MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Answer with the number only.\"}],\"max_tokens\":2048}")
say "smoke: $(echo "$out" | python3 -c 'import json,sys;m=json.load(sys.stdin)["choices"][0]["message"];print(len(m.get("reasoning_content") or ""),"reasoning chars;",repr((m["content"] or "")[:60]))' 2>&1 | head -c 200)"
STALLPROBE_SCALE=2 timeout 900 python3 $W/src/tools/stallprobe.py $HOST:$PORT $L $RUN_DIR/gate.json > $RUN_DIR/gate.log 2>&1 || true
say "gate: $(grep RESULT $RUN_DIR/gate.log || echo 'no result')"
grep -q 'RESULT PASS' $RUN_DIR/gate.log || { say "FATAL: gate failed"; exit 4; }
if [ "$GSM8K_N" != 0 ]; then
  IMGG=$(docker ps --format '{{.Image}}' --filter name=$CPREFIX-$FRONT | head -1)
  docker run --rm --network host -v /shared_nfs:/shared_nfs -e SERVED_MODEL_NAME=$SERVED_MODEL_NAME --entrypoint python3 $IMGG \
    $W/src/tools/gsm8k.py $HOST:$PORT $GSM8K_N $RUN_DIR/gsm8k.json > $RUN_DIR/gsm8k.log 2>&1 || true
  say "gsm8k: $(tail -1 $RUN_DIR/gsm8k.log)"
fi
[ "$CLIENT" = 1 ] || { say "CLIENT=0: server left up"; exit 0; }
mkdir -p $RUN_DIR/results $NODE_SCRATCH/agentx-runtime
say "client: AgentX C$(jq_ "p['conc']") 3600 s"
(
  set -a
  eval "$(python3 -c "
import json,shlex
for k,v in json.load(open('$PLAN'))['client_env'].items(): print(f'{k}={shlex.quote(v)}')
")"
  RESULT_DIR=$RUN_DIR/results RESULT_FILENAME=$(jq_ "p['recipe']") AGENTIC_OUTPUT_DIR=$RUN_DIR/results
  AIPERF_RUNTIME_DIR=$NODE_SCRATCH/agentx-runtime HF_HOME=$W/hf-home
  set +a
  cd $INFX_REPO && bash benchmarks/srt_agentic.sh
) > $RUN_DIR/client.log 2>&1 && rc=0 || rc=$?
say "client exit $rc"
exit $rc
