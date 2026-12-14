#!/bin/bash
# arm_vllm.sh <run_dir>: on the head (prefill) node, the runner job that srtctl's orchestrator played. Waits for every
# vllm serve ("Application startup complete."), for the router's discovery registry (1 prefill + all decodes), smoke-tests
# the P/D path, then runs the same InferenceX AgentX client as driver/arm.sh (agentx-harness from $INFX_REPO's
# benchmarks/srt_agentic.sh, dataset semianalysis_cc_traces_weka_062126 @23f152f6) against the router on localhost.
# CLIENT=0: stop after the smoke with everything up.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/vllm/vllm.env
RUN_DIR=$1; CLIENT=${CLIENT:-1}
PLAN=$RUN_DIR/plan.json
say() { echo "$(date -u +%T) arm: $*" | tee -a $RUN_DIR/arm.log; }
jq_() { python3 -c "import json;p=json.load(open('$PLAN'));print($1)"; }
SERVED=$(jq_ "p['served_model_name']")
NODES=$(jq_ "' '.join(n['name'] for n in p['nodes'])")
NDEC=$(jq_ "sum(n['role']=='decode' for n in p['nodes'])"); NPRE=$(jq_ "sum(n['role']=='prefill' for n in p['nodes'])")

say "waiting for servers ($NODES)"
for NODE in $NODES; do
  L=$RUN_DIR/$NODE/server.log; t0=$(date +%s)
  until grep -aq "Application startup complete." $L 2>/dev/null \
      || grep -aqE 'EngineCore failed|Engine core initialization failed|Traceback \(most recent' $L 2>/dev/null \
      || [ $(( $(date +%s) - t0 )) -gt 7200 ]; do sleep 15; done
  if ! grep -aq "Application startup complete." $L; then
    say "FATAL: $NODE not ready: $(grep -aE 'Error|Traceback' $L | tail -3 | cut -c1-240 | tr '\n' ' ')"; exit 1
  fi
  say "$NODE ready (waited $(( $(date +%s) - t0 )) s): $(grep -a 'GPU KV cache size' $L | tail -1 | sed 's/.*GPU KV/GPU KV/' | cut -c1-80)"
done

# Router readiness = srtctl's probe for a discovery connector: /health 200 once a prefill and a decode registered.
t0=$(date +%s)
until [ "$(curl -s -o /dev/null -w '%{http_code}' -m 5 localhost:$VLLM_ROUTER_PORT/health)" = 200 ] || [ $(( $(date +%s) - t0 )) -gt 600 ]; do sleep 5; done
R=$RUN_DIR/router/router.log
np=$(grep -ac "Add Prefill" $R || true); nd=$(grep -ac "Add Decode" $R || true)
say "router /health $(curl -s -o /dev/null -w '%{http_code}' -m 5 localhost:$VLLM_ROUTER_PORT/health); registered prefill $np/$NPRE decode $nd/$NDEC"
[ "$np" -ge "$NPRE" ] && [ "$nd" -ge "$NDEC" ] || { say "FATAL: router registry incomplete"; exit 2; }

chat() { curl -s -m 600 localhost:$VLLM_ROUTER_PORT/v1/chat/completions -H 'Content-Type: application/json' -H "X-Session-ID: smoke-$1" \
  -d "{\"model\":\"$SERVED\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Answer with the number only.\"}],\"max_tokens\":$2,\"temperature\":0$3}"; }
for i in 1 2 3 4; do
  out=$(chat $i 64 "")
  say "smoke $i: $(echo "$out" | python3 -c 'import json,sys;d=json.load(sys.stdin);print(d["usage"], repr((d["choices"][0]["message"]["content"] or "")[:60]))' 2>&1 | head -c 240)"
done
# Synthetic acceptance (golden AL) streams unverified draft tokens, so the text is not checked, only the P/D round trip.
grep -aq '"usage"' <(chat 9 512 ',"chat_template_kwargs":{"thinking":true}') || { say "FATAL: smoke request failed"; exit 3; }
say "smoke ok; decode logs: $(for n in $NODES; do printf '%s %s; ' $n "$(grep -ac 'POST /v1/chat/completions' $RUN_DIR/$n/server.log)"; done)"

[ "$CLIENT" = 1 ] || { say "CLIENT=0: servers left up for inspection"; exit 0; }
EXP=$(jq_ "p['recipe']")
mkdir -p $RUN_DIR/results $NODE_SCRATCH/agentx-runtime $W/hf-home
say "client: AgentX C$(jq_ "p['conc']") $(jq_ "p['duration']") s -> $RUN_DIR/results"
(
  set -a
  eval "$(python3 -c "
import json,shlex
for k,v in json.load(open('$PLAN'))['client_env'].items(): print(f'{k}={shlex.quote(v)}')
")"
  RESULT_DIR=$RUN_DIR/results RESULT_FILENAME=$EXP AGENTIC_OUTPUT_DIR=$RUN_DIR/results
  AIPERF_RUNTIME_DIR=$NODE_SCRATCH/agentx-runtime HF_HOME=$W/hf-home
  set +a
  cd $INFX_REPO && bash benchmarks/srt_agentic.sh
) > $RUN_DIR/client.log 2>&1 && rc=0 || rc=$?
say "client exit $rc; results in $RUN_DIR/results"
exit $rc
