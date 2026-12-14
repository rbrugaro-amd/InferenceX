#!/bin/bash
# smoke_vllm_solo.sh <prefill|decode> <runner:ip>: from the login node. Single-node smoke of one role with the exact
# recipe args/env (render_vllm.py --solo): UMBP master + pool, router, vllm serve on that node; then one request straight
# to the server (no P/D pair, so the router never turns healthy), a torch-profiler window around a few more requests,
# trace_check.py, and everything removed again. Validates args, MegaMoE/DCP/MoRI-IO/UMBP init, the 1.8 TB UMBP pool
# registration on Spur, and that the profiler records named GPU kernels. Log: runner/logs/<runner>-smoke-*.log.
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/vllm/vllm.env
ROLE=$1; NODEE=$2; OVERRIDE=${OVERRIDE:-$W/overrides/vllm-1p2d-c64-repro.yaml}
RUN_DIR=$W/runs/$(date -u +%Y%m%dT%H%MZ)_vllm-smoke-$ROLE-${NODEE%%:*}
mkdir -p $RUN_DIR
python3 $VDRV/render_vllm.py --solo $ROLE --prefill "$NODEE" --decodes "" --override $OVERRIDE --out $RUN_DIR/plan.json
printf 'PREFILL="%s"\nDECODE=""\n' "$NODEE" > $RUN_DIR/TOPOLOGY
NODE=${ROLE}0
cat <<EOF | $RUNNER_DIR/q ${NODEE%%:*} smoke-$(basename $RUN_DIR)
source $VDRV/vllm.env
say() { echo "\$(date -u +%T) smoke: \$*"; }
cleanup() { docker ps -a --format '{{.Names}}' | grep '^$VLLM_CPREFIX-' | xargs -r docker rm -f >/dev/null; docker run --rm -v $UMBP_HOST_DIR:/u --entrypoint rm $VLLM_IMG -rf /u/k31-$(basename $RUN_DIR); docker run --rm -v $RUN_DIR:/r --entrypoint chown $VLLM_IMG -hR $(id -u):$(id -g) /r; }
trap cleanup EXIT
bash $VDRV/prep_vllm_node.sh || exit 1
bash $VDRV/serve_vllm_node.sh $RUN_DIR $NODE || exit 1
L=$RUN_DIR/$NODE/server.log; t0=\$(date +%s)
until grep -aq "Application startup complete." \$L 2>/dev/null; do
  docker ps --format '{{.Names}}' | grep -qx $VLLM_CPREFIX-$NODE || { say "FATAL: server exited"; tail -40 \$L | cut -c1-300; exit 1; }
  [ \$(( \$(date +%s) - t0 )) -lt 5400 ] || { say "FATAL: not ready in 90 min"; exit 1; }
  sleep 15
done
say "ready in \$(( \$(date +%s) - t0 )) s"
U=http://127.0.0.1:$VLLM_HTTP_PORT
req() { curl -s -m 600 \$U/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\":\"moonshotai/Kimi-K3.1-Pro\",\"messages\":[{\"role\":\"user\",\"content\":\"\$1\"}],\"max_tokens\":\$2,\"temperature\":0}"; }
say "request: \$(req 'What is 17*23? Answer with the number only.' 64 | head -c 600)"
say "start_profile HTTP \$(curl -s -o /dev/null -w '%{http_code}' -m 120 -X POST \$U/start_profile)"
LONG=\$(python3 -c "print(' '.join(['The quick brown fox jumps over the lazy dog %d.' % i for i in range(3000)]) + ' Summarize.')")
for i in 1 2 3; do req "\$LONG \$i" 128 > /dev/null & done; wait
say "stop_profile HTTP \$(curl -s -o /dev/null -w '%{http_code}' -m 1800 -X POST \$U/stop_profile)"
sleep 30
python3 $VDRV/trace_check.py $RUN_DIR/$NODE/torch_prof
say "metrics sample: \$(curl -s \$U/metrics | grep -cE '^vllm:') vllm: series"
grep -aE "Starting vLLM server|GPU KV cache size|MegaMoE: EP|Using AITER_MXFP4|Initializing MoRIIO worker|UMBP standalone worker attached|Sparse MLA ShardQ gate|Profiler with mode|Overriding to" \$L | cut -c1-220 | awk '!s[substr(\$0, index(\$0,"]"))]++' | head -20
EOF
echo "smoke queued: $RUN_DIR"
