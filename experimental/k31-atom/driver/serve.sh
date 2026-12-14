#!/bin/bash
# serve.sh <run_dir> <node_name>: start one plan node's ATOM server container on this host.
set -eo pipefail
source "$SITE_ENV"
source $INFX_REPO/benchmarks/check_env.sh
RUN_DIR=$1; NODE=$2
check_env_vars RUN_DIR NODE
PLAN=$RUN_DIR/plan.json
node() { python3 -c "import json;n=[n for n in json.load(open('$PLAN'))['nodes'] if n['name']=='$NODE'][0];print($1)"; }
ROLE=$(node "n['role']"); IP=$(node "n['ip']")
IMAGE=$(python3 -c "import json;print(json.load(open('$PLAN'))['image'])")
MYIP=$(ip -4 -br addr show $NIC | awk '{print $3}' | cut -d/ -f1)
[ "$MYIP" = "$IP" ] || { echo "serve.sh: $NODE belongs on $IP, this host is $MYIP"; exit 2; }

mkdir -p $RUN_DIR/$NODE $NODE_SCRATCH
ENVF=$RUN_DIR/$NODE/container.env
node "'\n'.join(f'{k}={v}' for k, v in n['env'].items())" > $ENVF
cat >> $ENVF <<ENV
ATOM_HOST_IP=$IP
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
GLOO_SOCKET_IFNAME=$NIC
NCCL_SOCKET_IFNAME=$NIC
ENV
mapfile -t ARGV < <(node "'\n'.join(n['argv'])")

NAME=$CPREFIX-$NODE
docker rm -f $NAME >/dev/null 2>&1 || true
echo "serve.sh: $NODE ($ROLE) on $MYIP image $IMAGE $(date -u +%FT%TZ)"
echo "argv: ${ARGV[*]}" > $RUN_DIR/$NODE/command.txt
docker image inspect --format '{{.Id}} {{json .RepoDigests}}' "$IMAGE" > $RUN_DIR/$NODE/image.txt
docker run -d --init --name $NAME --network host --ipc host --cap-add SYS_NICE --cap-add SYS_PTRACE --cap-add IPC_LOCK \
  --cap-add NET_RAW --security-opt seccomp=unconfined --device /dev/kfd --device /dev/dri --device /dev/infiniband \
  --group-add video --ulimit memlock=-1 --ulimit nofile=1048576:1048576 --shm-size 256g \
  $DATA_MOUNTS -v $RUN_DIR/$NODE:/logs -v $NODE_SCRATCH:/scratch $SITE_DOCKER_ARGS \
  --env-file $ENVF --entrypoint bash "$IMAGE" \
  -c "cd / && cat /opt/infx/MANIFEST > /logs/pre.log && exec python3 -m atom.entrypoints.openai_server \"\$@\" > /logs/server.log 2>&1" \
  serve "${ARGV[@]}"
