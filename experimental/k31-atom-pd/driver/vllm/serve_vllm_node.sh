#!/bin/bash
# serve_vllm_node.sh <run_dir> <node>: on the node's host (runner job). Starts, in srtctl's order, what the recipe runs on
# this node: [head] umbp-master -> umbp-pool -> [head] vllm-router -> vllm serve. Returns once the server container is
# up (readiness is arm_vllm.sh's job). All containers are infx-vllm-*, image $VLLM_IMG (the reference digest).
set -eo pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/vllm/vllm.env
source $INFX_REPO/benchmarks/check_env.sh
RUN_DIR=$1; NODE=$2
check_env_vars RUN_DIR NODE
PLAN=$RUN_DIR/plan.json
RUNID=$(basename $RUN_DIR)
q() { python3 -c "import json;p=json.load(open('$PLAN'));$1"; }
IP=$(q "print([n['ip'] for n in p['nodes'] if n['name']=='$NODE'][0])")
HEAD_IP=$(q "print(p['head_ip'])")
MYIP=$(ip -4 -br addr show $NIC | awk '{print $3}' | cut -d/ -f1)
[ "$MYIP" = "$IP" ] || { echo "serve_vllm_node.sh: $NODE belongs on $IP, this host is $MYIP"; exit 2; }
say() { echo "$(date -u +%T) serve[$NODE]: $*"; }

# The recipe's /dev/shm:/umbp-host mount and the pool preamble's "ln -sfnT /umbp-host/k31-<job> /logs/umbp".
mkdir -p $RUN_DIR/$NODE/torch_prof $RUN_DIR/$NODE/umbp_svc
# The dir itself is made inside the pool container (below): a runner job's /dev/shm is the Slurm job's private tmpfs,
# not the docker host's, so a mkdir here would not be seen by the containers.
ln -sfnT /umbp-host/k31-$RUNID $RUN_DIR/$NODE/umbp
mkdir -p $NODE_SCRATCH/vllm-hf

COMMON="--network host --ipc host --cap-add SYS_NICE --cap-add SYS_PTRACE --cap-add IPC_LOCK --cap-add NET_RAW
  --security-opt seccomp=unconfined --device /dev/kfd --device /dev/dri --device /dev/infiniband --group-add video
  --ulimit memlock=-1 --ulimit nofile=1048576:1048576
  -v /shared_nfs:/shared_nfs -v $RUN_DIR/$NODE:/logs -v $UMBP_HOST_DIR:/umbp-host -v $NODE_SCRATCH/vllm-hf:/hf_hub_cache
  $VLLM_IONIC_MOUNT"

envfile() {  # envfile <out> <python expr giving the env dict>
  python3 - "$PLAN" > $1 <<EOF
import json, sys
p = json.load(open(sys.argv[1]))
for k, v in ($2).items():
    print(f"{k}={v}")
EOF
}

# ---- UMBP master (head only) ----
if [ "$IP" = "$HEAD_IP" ]; then
  envfile $RUN_DIR/$NODE/umbp_svc/master.env "[s for s in p['services'] if s['name']=='umbp-master'][0]['env']"
  mapfile -t MARGV < <(q "print('\n'.join([s for s in p['services'] if s['name']=='umbp-master'][0]['argv']))")
  docker rm -f $VLLM_CPREFIX-umbp-master >/dev/null 2>&1 || true
  docker run -d --name $VLLM_CPREFIX-umbp-master $COMMON --env-file $RUN_DIR/$NODE/umbp_svc/master.env --entrypoint bash \
    $VLLM_IMG -c 'exec "$@" > /logs/umbp_svc/umbp-master.log 2>&1' master "${MARGV[@]}" >/dev/null
  for i in $(seq 180); do (exec 3<>/dev/tcp/127.0.0.1/$UMBP_MASTER_PORT) 2>/dev/null && break; sleep 5; done
  (exec 3<>/dev/tcp/127.0.0.1/$UMBP_MASTER_PORT) 2>/dev/null || { say "FATAL: umbp-master not listening"; exit 1; }
  say "umbp-master ready on :$UMBP_MASTER_PORT"
else
  for i in $(seq 180); do (exec 3<>/dev/tcp/$HEAD_IP/$UMBP_MASTER_PORT) 2>/dev/null && break; sleep 5; done
  (exec 3<>/dev/tcp/$HEAD_IP/$UMBP_MASTER_PORT) 2>/dev/null || { say "FATAL: umbp-master $HEAD_IP not reachable"; exit 1; }
fi

# ---- UMBP pool (every worker node) ----
envfile $RUN_DIR/$NODE/umbp_svc/pool.env "[s for s in p['services'] if s['name']=='umbp-pool' and s['node']=='$NODE'][0]['env']"
docker rm -f $VLLM_CPREFIX-umbp-pool >/dev/null 2>&1 || true
docker run -d --name $VLLM_CPREFIX-umbp-pool $COMMON --env-file $RUN_DIR/$NODE/umbp_svc/pool.env -e K31_UMBP_DIR=/umbp-host/k31-$RUNID \
  --entrypoint bash $VLLM_IMG -c 'exec > /logs/umbp_svc/umbp-pool.log 2>&1; umask 077; mkdir -p "$K31_UMBP_DIR"; exec /usr/local/bin/umbp_standalone_server' >/dev/null
PAT='\[StandaloneServer\] running on .* backend=configured'
t0=$(date +%s)
until grep -aqE "$PAT" $RUN_DIR/$NODE/umbp_svc/umbp-pool.log 2>/dev/null; do
  docker ps --format '{{.Names}}' | grep -qx $VLLM_CPREFIX-umbp-pool || { say "FATAL: umbp-pool exited: $(tail -3 $RUN_DIR/$NODE/umbp_svc/umbp-pool.log | tr '\n' ' ' | cut -c1-400)"; exit 1; }
  [ $(( $(date +%s) - t0 )) -lt 900 ] || { say "FATAL: umbp-pool not ready in 900 s"; exit 1; }
  sleep 2
done
say "umbp-pool ready in $(( $(date +%s) - t0 )) s: $(grep -aE 'PageBackend\] Init tier|DistributedClient\] initialized' $RUN_DIR/$NODE/umbp_svc/umbp-pool.log | cut -c1-220 | tr '\n' ' ')"

# ---- vllm-router (head only, before the workers so their MoRI-IO heartbeats find it, as srtctl does) ----
if [ "$IP" = "$HEAD_IP" ]; then
  mkdir -p $RUN_DIR/router
  envfile $RUN_DIR/router/router.env "p['router']['env']"
  mapfile -t RARGV < <(q "print('\n'.join(p['router']['argv']))")
  docker rm -f $VLLM_CPREFIX-router >/dev/null 2>&1 || true
  docker run -d --name $VLLM_CPREFIX-router --network host --ulimit nofile=1048576:1048576 -v $RUN_DIR/router:/logs \
    --env-file $RUN_DIR/router/router.env --entrypoint bash $VLLM_IMG -c 'exec "$@" > /logs/router.log 2>&1' router "${RARGV[@]}" >/dev/null
  echo "argv: ${RARGV[*]}" > $RUN_DIR/router/command.txt
  for i in $(seq 60); do grep -aq "Starting server on" $RUN_DIR/router/router.log 2>/dev/null && break; sleep 2; done
  say "router: $(grep -a 'Starting server on\|Router ready' $RUN_DIR/router/router.log | sed 's/\x1b\[[0-9;]*m//g' | cut -c1-160 | tr '\n' ' ')"
fi

# ---- vllm serve ----
ENVF=$RUN_DIR/$NODE/container.env
envfile $ENVF "[n for n in p['nodes'] if n['name']=='$NODE'][0]['env']"
mapfile -t ARGV < <(q "print('\n'.join([n for n in p['nodes'] if n['name']=='$NODE'][0]['argv']))")
printf '%q ' "${ARGV[@]}" | sed 's/^/argv: /' > $RUN_DIR/$NODE/command.txt; echo >> $RUN_DIR/$NODE/command.txt
NAME=$VLLM_CPREFIX-$NODE
docker rm -f $NAME >/dev/null 2>&1 || true
say "vllm serve $NODE on $MYIP, image $VLLM_IMG $(docker image inspect $VLLM_IMG --format '{{.Id}}')"
docker run -d --name $NAME $COMMON --env-file $ENVF --entrypoint bash $VLLM_IMG \
  -c 'cd / && exec "$@" > /logs/server.log 2>&1' serve "${ARGV[@]}" >/dev/null
say "started $NAME"
