#!/bin/bash
# store_run.sh <run_dir>: on node 106 (runner s1). Mooncake Store (8 per-NIC pools: one master + one owner per ionic NIC)
# + one aggregated TP8 (DCP1) K3.1-Pro server with the mooncake_store offload connector, stall probe, AgentX client,
# then teardown and chown. Stages can be skipped with STAGES="store weights serve arm client down" (default all).
set -o pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
RUN_DIR=$1; PLAN=$RUN_DIR/plan.json
STAGES=${STAGES:-"wait store weights serve arm client down"}
has() { [[ " $STAGES " == *" $1 "* ]]; }
say() { echo "$(date -u +%T) store: $*" | tee -a $RUN_DIR/arm.log; }
jq_() { python3 -c "import json;p=json.load(open('$PLAN'));print($1)"; }
IMG=$(jq_ "p['image']"); IP=$(jq_ "p['nodes'][0]['ip']"); PORT=$(jq_ "p['port']"); GIB=$(jq_ "p['store']['owner_gib']")
export SERVED_MODEL_NAME=$(jq_ "p['served_model_name']")
SV=$RUN_DIR/solo0; ST=$RUN_DIR/store; mkdir -p $SV $ST
CTR=$CPREFIX-store-solo0
U=$(id -u):$(id -g)
down() {
  say "teardown"
  docker ps -a --format '{{.Names}}' | grep -E '^infx-store-' | xargs -r docker rm -f >> $RUN_DIR/arm.log 2>&1
  docker run --rm -v $RUN_DIR:/r --entrypoint chown $IMG -R $U /r
  say "teardown done: $(docker ps --format '{{.Names}}' | grep -c '^infx-') infx containers left"
}
has down && trap down EXIT

if has wait; then
  PREV=$W/runs/20261207T2221Z_al-exp1-prefixoff
  say "waiting for $PREV client exit and no infx-solo0"
  until grep -q 'client exit' $PREV/arm.log && ! docker ps --format '{{.Names}}' | grep -qx infx-solo0; do sleep 30; done
  say "node free: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
fi
[ "$(docker image inspect $IMG --format '{{.Id}}')" = "$(jq_ "p['image_id']")" ] || { say "FATAL: image id mismatch"; exit 2; }

COMMON="--network host --ipc host --cap-add SYS_NICE --cap-add IPC_LOCK --cap-add SYS_PTRACE --security-opt seccomp=unconfined
  --device /dev/kfd --device /dev/dri --device /dev/infiniband --group-add video --ulimit memlock=-1 --ulimit nofile=1048576:1048576
  --shm-size 256g $IONIC_FIX"
NUMA_EXEC=/app/ATOM/.github/scripts/atomesh/numa_exec.py
SENV="-e HIP_VISIBLE_DEVICES=-1 -e CUDA_VISIBLE_DEVICES=-1 -e MC_NUM_QP_PER_EP=1 -e MC_GID_INDEX=1"

if has store; then
  say "store: free before: $(free -g | awk '/Mem/{print "used",$3,"free",$4,"cache",$6}')"
  # One master per NIC pool (ports +100 per pool), all on NUMA 1, in one container.
  MCMD=""
  for i in 0 1 2 3 4 5 6 7; do
    MCMD+="python3 $NUMA_EXEC 1 mooncake_master --rpc_port=$((26051+100*i)) --rpc_thread_num=32 --enable_http_metadata_server=true --http_metadata_server_host=0.0.0.0 --http_metadata_server_port=$((26080+100*i)) --metrics_port=$((26090+100*i)) --default_kv_lease_ttl=10000 --eviction_high_watermark_ratio=0.90 --eviction_ratio=0.05 --allocation_strategy=random --memory_allocator=offset --client_ttl=10 > /logs/master-ionic_$i.log 2>&1 & "
  done
  echo "$MCMD" > $ST/master_cmd.txt
  docker run -d --name $CPREFIX-store-master $COMMON $SENV -v $ST:/logs --entrypoint bash $IMG -c "$MCMD wait" >> $RUN_DIR/arm.log
  for i in 0 1 2 3 4 5 6 7; do
    t0=$(date +%s)
    until curl -s -o /dev/null -m 3 "http://$IP:$((26080+100*i))/metadata?key=probe" && timeout 3 bash -c "exec 3<>/dev/tcp/$IP/$((26051+100*i))" 2>/dev/null; do
      [ $(( $(date +%s) - t0 )) -gt 120 ] && { say "FATAL: master $i not up"; tail -5 $ST/master-ionic_$i.log; exit 3; }; sleep 2
    done
  done
  say "store: 8 masters up"
  for i in 0 1 2 3 4 5 6 7; do
    N=$(( i < 4 ? 0 : 1 ))
    OCMD="ulimit -l unlimited; exec python3 $NUMA_EXEC $N mooncake_client --host=$IP --port=$((26052+i)) --master_server_address=$IP:$((26051+100*i)) --metadata_server=http://$IP:$((26080+100*i))/metadata --protocol=rdma --device_names=ionic_$i --global_segment_size=$((GIB*1024*1024*1024)) --local_buffer_size=0 --threads=4"
    echo "$OCMD" > $ST/owner-ionic_${i}_cmd.txt
    docker run -d --name $CPREFIX-store-owner$i $COMMON $SENV -e GLIBC_TUNABLES=glibc.malloc.hugetlb=1 -e MC_MAX_MR_SIZE=68719476736 \
      -e MC_TCP_BIND_ADDRESS=$IP -v $ST:/logs --entrypoint bash $IMG -c "$OCMD > /logs/owner-ionic_$i.log 2>&1" >> $RUN_DIR/arm.log
  done
  want=$((GIB*1024*1024*1024)); t0=$(date +%s)
  for i in 0 1 2 3 4 5 6 7; do
    until curl -s -m 5 http://$IP:$((26090+100*i))/metrics | awk -v w=$want '$1=="master_total_capacity_bytes"{f=($2+0>=w)} END{exit !f}'; do
      grep -qE "Failed to setup client|Failed to mount|Check failed|FATAL" $ST/owner-ionic_*.log 2>/dev/null && { say "FATAL: owner failed: $(grep -hE 'Failed|Check failed|FATAL' $ST/owner-ionic_*.log | head -3)"; exit 3; }
      docker ps --format '{{.Names}}' | grep -qx $CPREFIX-store-owner$i || { say "FATAL: owner $i exited: $(tail -3 $ST/owner-ionic_$i.log)"; exit 3; }
      [ $(( $(date +%s) - t0 )) -gt 1200 ] && { say "FATAL: owner capacity timeout"; exit 3; }; sleep 5
    done
  done
  say "store: 8 pools at capacity ${GIB} GiB each after $(( $(date +%s) - t0 )) s; free: $(free -g | awk '/Mem/{print "used",$3,"free",$4,"cache",$6}')"
  # Store metrics sampler (non-histogram master_* gauges/counters per pool), every 60 s while the master lives.
  ( while docker ps --format '{{.Names}}' | grep -qx $CPREFIX-store-master; do
      for i in 0 1 2 3 4 5 6 7; do
        curl -s -m 5 http://$IP:$((26090+100*i))/metrics | grep -E '^master_' | grep -vE '_bucket|_sum\b|_count\b' | sed "s/^/$(date -u +%T) p$i /"
      done >> $ST/metrics.log; sleep 60
    done ) > /dev/null 2>&1 &
fi

if has weights; then
  t0=$(date +%s)
  find $MODEL_PATH -name '*.safetensors' -print0 | xargs -0 -P 16 -n 4 cat > /dev/null
  say "weights pre-read in $(( $(date +%s) - t0 )) s; free: $(free -g | awk '/Mem/{print "used",$3,"free",$4,"cache",$6}')"
fi

if has serve; then
  python3 -c "
import json;n=json.load(open('$PLAN'))['nodes'][0]
for k,v in n['env'].items(): print(f'{k}={v}')" > $SV/container.env
  printf 'ATOM_HOST_IP=%s\nHIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7\nGLOO_SOCKET_IFNAME=%s\nNCCL_SOCKET_IFNAME=%s\n' $IP $NIC $NIC >> $SV/container.env
  mapfile -t ARGV < <(jq_ "'\n'.join(p['nodes'][0]['argv'])")
  echo "argv: ${ARGV[*]}" > $SV/command.txt
  docker rm -f $CTR > /dev/null 2>&1
  docker run -d --name $CTR $COMMON -v /shared_nfs:/shared_nfs -v $SV:/logs -v $NODE_SCRATCH:/scratch --env-file $SV/container.env \
    --entrypoint bash $IMG -c "cd / && exec python3 -m atom.entrypoints.openai_server \"\$@\" > /logs/server.log 2>&1" serve "${ARGV[@]}" >> $RUN_DIR/arm.log
  say "server container started"
fi

if has arm; then
  L=$SV/server.log; t0=$(date +%s)
  until grep -aq 'ready to accept' $L 2>/dev/null || grep -aqE 'Traceback|died unexpectedly' $L 2>/dev/null || ! docker ps --format '{{.Names}}' | grep -qx $CTR || [ $(( $(date +%s) - t0 )) -gt 3600 ]; do sleep 15; done
  grep -aq 'ready to accept' $L || { sleep 20; say "FATAL: server not ready: $(grep -aE 'Error' $L | tail -3 | cut -c1-300 | tr '\n' ' ')"; exit 1; }
  say "ready after $(( $(date +%s) - t0 )) s"
  for i in $(seq 60); do curl -s -m 5 -o /dev/null localhost:$PORT/health && break; sleep 2; done
  ( exec bash $DRV/diag.sh $RUN_DIR solo0 $CTR ) > $SV/diag.out 2>&1 &
  out=$(curl -s -m 600 localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$SERVED_MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Answer with the number only.\"}],\"max_tokens\":2048}")
  say "smoke: $(echo "$out" | python3 -c 'import json,sys;m=json.load(sys.stdin)["choices"][0]["message"];print(len(m.get("reasoning_content") or ""),"reasoning chars;",repr((m["content"] or "")[:60]))' 2>&1 | head -c 200)"
  STALLPROBE_SCALE=2 timeout 900 python3 $W/src/tools/stallprobe.py localhost:$PORT $L $RUN_DIR/gate.json > $RUN_DIR/gate.log 2>&1
  say "gate: $(grep RESULT $RUN_DIR/gate.log || echo 'no result')"
fi

if has client; then
  mkdir -p $RUN_DIR/results $NODE_SCRATCH/agentx-runtime
  say "client: AgentX C$(jq_ "p['conc']") $(jq_ "p['client_env']['DURATION']") s"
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
  ) > $RUN_DIR/client.log 2>&1; rc=$?
  say "client exit $rc"
fi
if has hold; then say "hold: sleeping ${HOLD_S:-0} s"; sleep ${HOLD_S:-0}; fi
