#!/bin/bash
# store_pp8_run.sh <run_dir>: on the test node, after prep_node.sh (prefill, endpoints-dspark) has loaded/tagged the
# endpoints prefill image. Mooncake Store (8 per-NIC pools: one master + one owner per ionic NIC, as store_run.sh) +
# one aggregated PP8 x TP1 K3.1-Pro + DSpark server on the endpoints prefill image with
# src/overlay-k31-prefill-dspark-store mounted (mooncake_store offload connector), smoke, stall gate, optional GSM8K,
# AgentX client, teardown.
# STAGES (default "preflight store weights serve arm client down"); GSM8K_N (default 200, 0 = skip);
# STORE_IMG: image for mooncake_master/mooncake_client (default the nightly store_run.sh verified them on).
set -o pipefail
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
RUN_DIR=$1; PLAN=$RUN_DIR/plan.json
STAGES=${STAGES:-"preflight store weights serve arm client down"}
GSM8K_N=${GSM8K_N:-200}
STORE_IMG=${STORE_IMG:-rocm/atom-dev:nightly_202612071510}
OVL=$W/src/overlay-k31-prefill-dspark-store
has() { [[ " $STAGES " == *" $1 "* ]]; }
say() { echo "$(date -u +%T) store-pp8: $*" | tee -a $RUN_DIR/arm.log; }
jq_() { python3 -c "import json;p=json.load(open('$PLAN'));print($1)"; }
IMG=$IMG_PREFILL; IP=$(jq_ "p['nodes'][0]['ip']"); PORT=$(jq_ "p['port']"); GIB=$(jq_ "p['store']['owner_gib']")
export SERVED_MODEL_NAME=$(jq_ "p['served_model_name']")
SV=$RUN_DIR/solo0; ST=$RUN_DIR/store; mkdir -p $SV $ST
CTR=$CPREFIX-store-solo0
U=$(id -u):$(id -g)
down() {
  say "teardown"
  docker ps -a --format '{{.Names}}' | grep -E "^$CPREFIX-store-" | xargs -r docker rm -f >> $RUN_DIR/arm.log 2>&1
  docker run --rm -v $RUN_DIR:/r --entrypoint chown $IMG -R $U /r
  say "teardown done: $(docker ps --format '{{.Names}}' | grep -c "^$CPREFIX-") $CPREFIX containers left"
}
has down && trap down EXIT

MYIP=$(ip -4 -br addr show $NIC | awk '{print $3}' | cut -d/ -f1)
[ "$MYIP" = "$IP" ] || { say "FATAL: plan is for $IP, this host is $MYIP"; exit 2; }
[ "$(docker image inspect $IMG --format '{{.Id}}' 2>/dev/null)" = "$IMG_PREFILL_ID" ] || { say "FATAL: $IMG is not $IMG_PREFILL_ID (run prep_node.sh prefill 0 endpoints-dspark)"; exit 2; }
docker image inspect $STORE_IMG > /dev/null 2>&1 || { say "FATAL: store image $STORE_IMG missing on this node"; exit 2; }
source $OVL/mounts.env
MOUNTS="$HCA_OVERLAY $OVERLAY_MOUNTS"

COMMON="--network host --ipc host --cap-add SYS_NICE --cap-add IPC_LOCK --cap-add SYS_PTRACE --cap-add NET_RAW --security-opt seccomp=unconfined
  --device /dev/kfd --device /dev/dri --device /dev/infiniband --group-add video --ulimit memlock=-1 --ulimit nofile=1048576:1048576
  --shm-size 256g $IONIC_FIX"
NUMA_EXEC=/app/ATOM/.github/scripts/atomesh/numa_exec.py
SENV="-e HIP_VISIBLE_DEVICES=-1 -e CUDA_VISIBLE_DEVICES=-1 -e MC_NUM_QP_PER_EP=1 -e MC_GID_INDEX=1"

if has preflight; then
  # The overlay's base files must be the image's, or a mounted file would sit on a different neighbour.
  files=$(awk '$1!="new"{print $2}' $OVL/BASE_MD5 | tr '\n' ' ')
  got=$(docker run --rm --entrypoint md5sum $IMG $files)
  while read -r want f; do
    [ "$want" = new ] && continue
    [ "$(echo "$got" | awk -v f="$f" '$2==f{print $1}')" = "$want" ] || { say "FATAL: BASE MISMATCH $f"; exit 1; }
  done < $OVL/BASE_MD5
  say "preflight: overlay base files match ($(wc -l < $OVL/BASE_MD5) files, $(cat $OVL/SOURCE_COMMIT))"
  # The server's Store client is the endpoints image's mooncake; the masters/owners are $STORE_IMG's. Record both and
  # check the client has the API the connector calls.
  docker run --rm $MOUNTS --entrypoint bash $IMG -c "cd / && python3 - <<'EOF'
import importlib.metadata as md
for d in ('mooncake-transfer-engine', 'mooncake', 'mooncake-transfer-engine-rocm'):
    try: print('server mooncake', d, md.version(d))
    except Exception: pass
from mooncake.store import MooncakeDistributedStore, ReplicateConfig
s = MooncakeDistributedStore()
# What atom/kv_transfer/offload/mooncake_store/client.py calls.
need = ('setup', 'register_buffer', 'unregister_buffer', 'batch_is_exist', 'batch_put_from', 'batch_get_into',
        'batch_put_session_start', 'batch_put_session_end', 'batch_put_session_revoke', 'remove', 'close')
miss = [n for n in need if not hasattr(s, n)]
print('server Store client API missing:', miss or 'none')
assert not miss, miss
import atom.kv_transfer.offload.mooncake_store.state_tier as st
print('overlay state tier', st.__file__)
EOF" > $ST/preflight_server.log 2>&1 || { say "FATAL: server image Store client check failed: $(tail -3 $ST/preflight_server.log | tr '\n' ' ')"; exit 2; }
  docker run --rm --entrypoint bash $STORE_IMG -c "pip list 2>/dev/null | grep -i mooncake; which mooncake_master mooncake_client" > $ST/preflight_store.log 2>&1
  say "preflight: server $(grep -h 'server mooncake' $ST/preflight_server.log | tr '\n' ' '); store image $(grep -i mooncake $ST/preflight_store.log | head -1)"
fi

if has store; then
  say "store: free before: $(free -g | awk '/Mem/{print "used",$3,"free",$4,"cache",$6}')"
  MCMD=""
  for i in 0 1 2 3 4 5 6 7; do
    MCMD+="python3 $NUMA_EXEC 1 mooncake_master --rpc_port=$((26051+100*i)) --rpc_thread_num=32 --enable_http_metadata_server=true --http_metadata_server_host=0.0.0.0 --http_metadata_server_port=$((26080+100*i)) --metrics_port=$((26090+100*i)) --default_kv_lease_ttl=10000 --eviction_high_watermark_ratio=0.90 --eviction_ratio=0.05 --allocation_strategy=random --memory_allocator=offset --client_ttl=10 > /logs/master-ionic_$i.log 2>&1 & "
  done
  echo "$MCMD" > $ST/master_cmd.txt
  docker run -d --name $CPREFIX-store-master $COMMON $SENV -v $ST:/logs --entrypoint bash $STORE_IMG -c "$MCMD wait" >> $RUN_DIR/arm.log
  for i in 0 1 2 3 4 5 6 7; do
    t0=$(date +%s)
    until curl -s -o /dev/null -m 3 "http://$IP:$((26080+100*i))/metadata?key=probe" && timeout 3 bash -c "exec 3<>/dev/tcp/$IP/$((26051+100*i))" 2>/dev/null; do
      [ $(( $(date +%s) - t0 )) -gt 120 ] && { say "FATAL: master $i not up"; tail -5 $ST/master-ionic_$i.log; exit 3; }; sleep 2
    done
  done
  say "store: 8 masters up"
  for i in 0 1 2 3 4 5 6 7; do
    N=$(( i < 4 ? 0 : 1 ))
    # OWNER_NUMA pins every owner to one NUMA node (e.g. when the other node's free memory is held by page cache).
    [ -n "$OWNER_NUMA" ] && N=$OWNER_NUMA
    OCMD="ulimit -l unlimited; exec python3 $NUMA_EXEC $N mooncake_client --host=$IP --port=$((26052+i)) --master_server_address=$IP:$((26051+100*i)) --metadata_server=http://$IP:$((26080+100*i))/metadata --protocol=rdma --device_names=ionic_$i --global_segment_size=$((GIB*1024*1024*1024)) --local_buffer_size=0 --threads=4"
    echo "$OCMD" > $ST/owner-ionic_${i}_cmd.txt
    docker run -d --name $CPREFIX-store-owner$i $COMMON $SENV -e GLIBC_TUNABLES=glibc.malloc.hugetlb=1 -e MC_MAX_MR_SIZE=68719476736 \
      -e MC_TCP_BIND_ADDRESS=$IP -v $ST:/logs --entrypoint bash $STORE_IMG -c "$OCMD > /logs/owner-ionic_$i.log 2>&1" >> $RUN_DIR/arm.log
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
  ( while docker ps --format '{{.Names}}' | grep -qx $CPREFIX-store-master; do
      for i in 0 1 2 3 4 5 6 7; do
        curl -s -m 5 http://$IP:$((26090+100*i))/metrics | grep -E '^master_' | grep -vE '_bucket|_sum\b|_count\b' | sed "s/^/$(date -u +%T) p$i /"
      done >> $ST/metrics.log; sleep 60
    done ) > /dev/null 2>&1 &
fi

if has weights; then
  t0=$(date +%s)
  find $MODEL_PATH -name '*.safetensors' -print0 | xargs -0 -P 16 -n 4 cat > /dev/null
  say "weights pre-read in $(( $(date +%s) - t0 )) s"
fi

if has serve; then
  mkdir -p $NODE_SCRATCH/flydsl_cache
  python3 -c "
import json;n=json.load(open('$PLAN'))['nodes'][0]
for k,v in n['env'].items(): print(f'{k}={v}')" > $SV/container.env
  printf 'ATOM_HOST_IP=%s\nHIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7\nGLOO_SOCKET_IFNAME=%s\nNCCL_SOCKET_IFNAME=%s\n' $IP $NIC $NIC >> $SV/container.env
  mapfile -t ARGV < <(jq_ "'\n'.join(p['nodes'][0]['argv'])")
  echo "argv: ${ARGV[*]}" > $SV/command.txt
  echo "mounts: $MOUNTS" >> $SV/command.txt
  docker rm -f $CTR > /dev/null 2>&1
  docker run -d --name $CTR $COMMON $MOUNTS -v /shared_nfs:/shared_nfs -v $SV:/logs -v $NODE_SCRATCH:/scratch --env-file $SV/container.env \
    --entrypoint bash $IMG -c "cd / && exec python3 -m atom.entrypoints.openai_server \"\$@\" > /logs/server.log 2>&1" serve "${ARGV[@]}" >> $RUN_DIR/arm.log
  say "server container started ($IMG + $(basename $OVL))"
fi

if has arm; then
  L=$SV/server.log; t0=$(date +%s)
  until grep -aq 'ready to accept' $L 2>/dev/null || grep -aqE 'Traceback|died unexpectedly' $L 2>/dev/null || ! docker ps --format '{{.Names}}' | grep -qx $CTR || [ $(( $(date +%s) - t0 )) -gt 3600 ]; do sleep 15; done
  grep -aq 'ready to accept' $L || { sleep 20; say "FATAL: server not ready: $(grep -aE 'Error' $L | tail -3 | cut -c1-300 | tr '\n' ' ')"; exit 1; }
  say "ready after $(( $(date +%s) - t0 )) s"
  # Every stage must have built its state tier over the Store, and the KV codec must hold MLA + DSA index only.
  say "state tiers: $(grep -ac 'kimi_k3 offload: state tier up (StoreStateCodec)' $L) of 8; $(grep -aE 'state tier off|keeps no state tier' $L | head -2 | cut -c1-200 | tr '\n' ' ')"
  for i in $(seq 60); do curl -s -m 5 -o /dev/null localhost:$PORT/health && break; sleep 2; done
  ( exec bash $DRV/diag.sh $RUN_DIR solo0 $CTR ) > $SV/diag.out 2>&1 &
  smoke() {
    curl -s -m 600 localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
      -d "{\"model\":\"$SERVED_MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17*23? Answer with the number only.\"}],\"max_tokens\":2048}" \
      | python3 -c 'import json,sys;m=json.load(sys.stdin)["choices"][0]["message"];print(len(m.get("reasoning_content") or ""),"reasoning chars;",repr((m["content"] or "")[:60]))' 2>&1 | head -c 200
  }
  say "smoke: $(smoke)"
  STALLPROBE_SCALE=2 timeout 900 python3 $W/src/tools/stallprobe.py localhost:$PORT $L $RUN_DIR/gate.json > $RUN_DIR/gate.log 2>&1
  say "gate: $(grep RESULT $RUN_DIR/gate.log || echo 'no result')"
  say "store hits so far: $(grep -acE 'mooncake.?store.*(load|hit)' $L) load lines; state loads: $(grep -ac 'state load' $L)"
  if [ "$GSM8K_N" != 0 ]; then
    docker run --rm --network host -v /shared_nfs:/shared_nfs -e SERVED_MODEL_NAME=$SERVED_MODEL_NAME --entrypoint python3 $IMG \
      $W/src/tools/gsm8k.py localhost:$PORT $GSM8K_N $RUN_DIR/gsm8k.json > $RUN_DIR/gsm8k.log 2>&1 || true
    say "gsm8k: $(tail -1 $RUN_DIR/gsm8k.log)"
    # Run again: the second pass is served off prefix hits (HBM, then Store once HBM evicts), ring included.
    docker run --rm --network host -v /shared_nfs:/shared_nfs -e SERVED_MODEL_NAME=$SERVED_MODEL_NAME --entrypoint python3 $IMG \
      $W/src/tools/gsm8k.py localhost:$PORT $GSM8K_N $RUN_DIR/gsm8k2.json > $RUN_DIR/gsm8k2.log 2>&1 || true
    say "gsm8k (repeat): $(tail -1 $RUN_DIR/gsm8k2.log)"
  fi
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
