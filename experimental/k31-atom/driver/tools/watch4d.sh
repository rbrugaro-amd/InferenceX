#!/bin/bash
# watch4d.sh (watch4c.sh on spur_storetimeout.env, no SLOW default, prep must print "prep_node: OK"; watch4b.sh with the PP8 prefill chunk budget at 16384; falls back to the 8192 base if the servers do
# not come up): wait for 4 running jobs, prepare new nodes as soon as they appear (runner, image pull, weights into page
# cache), then run the 2P1D C=256 scored hour and, if every node has the time, the C=384 hour.
# Roles: the DP16/EP16 decode on two non-burst jobs (job name without "burst"), the PP8 prefills on the other two.
# Repeat runs of a config that already passed: smoke stays, the per-prefill probe is off (PREFILL_GATE=0).
set -o pipefail
export SITE_ENV=/home/rbrugaro/code/InferenceX-k31v2/experimental/k31-atom/driver/sites/spur_storetimeout.env
source $SITE_ENV
IMG=rocm/mlperf-inference:infx-k31-atom-nightly_202612131458-rocm10.0-04f5ac13c
SLOW=${SLOW:-}
O=/home/rbrugaro/code/InferenceX-k31v2/experimental/k31-atom/recipes/pp8-adp16ep16
declare -A IP JOB BURST
say() { echo "$(date -u +%T) $*"; }
mins_left() { squeue -h -j $1 -o "%L" | awk -F'[-:]' '{if(NF==4)print $1*1440+$2*60+$3; else if(NF==3)print $1*60+$2; else print $1}'; }
prep() {  # <tag> <job>: runner + image + page cache, once per job
  local t=$1 j=$2
  [ -e $RUNNER_DIR/queue-$t/prep-$j.done ] || [ -e $RUNNER_DIR/queue-$t/prep-$j.sh ] || [ -e $RUNNER_DIR/queue-$t/prep-$j.running ] && return
  [ -n "$(find $RUNNER_DIR/heartbeat-$t -mmin -2 2>/dev/null)" ] || { bash $DRV/start_runner.sh $j $t >/dev/null; sleep 10; }
  echo "export SITE_ENV=$SITE_ENV; docker image inspect $IMG >/dev/null 2>&1 || docker pull -q $IMG; bash $DRV/prep_node.sh $IMG 1" | $DRV/q $t prep-$j >/dev/null
  say "prep queued on $t (job $j)"
}
while true; do
  mapfile -t J < <(squeue -u rbrugaro -h -t R -o "%i %N %j")
  for l in "${J[@]}"; do
    read -r j host name <<< "$l"; t=n${host##*-}
    JOB[$t]=$j; [[ $name == *burst* ]] && BURST[$t]=1 || BURST[$t]=0
    [ -n "${IP[$t]}" ] || IP[$t]=$(timeout 60 spur exec $j bash -c "ip -4 -o addr show ens3 | awk '{print \$4}' | cut -d/ -f1" 2>/dev/null)
    prep $t $j
  done
  # Only nodes with time for a scored hour (>= 105 min) count, so jobs about to end are not mixed with fresh ones.
  ready=(); for l in "${J[@]}"; do read -r j host name <<< "$l"; t=n${host##*-}; [ -e $RUNNER_DIR/queue-$t/prep-$j.done ] && grep -q "prep_node: OK" $RUNNER_DIR/logs/$t-prep-$j.log 2>/dev/null && [ -n "${IP[$t]}" ] && [ "$(mins_left $j)" -ge 105 ] && ready+=($t); done
  if [ ${#ready[@]} -ge 4 ]; then
    # SLOW: nodes seen loading weights at half speed, kept out of the decode (it loads the most per node and its
    # ranks time out at the MegaMoEInternode barrier after 300 s waiting for a slow peer).
    nb=(); bb=(); sl=(); for t in "${ready[@]}"; do
      if [[ " $SLOW " == *" $t "* ]]; then sl+=($t); elif [ "${BURST[$t]}" = 0 ]; then nb+=($t); else bb+=($t); fi; done
    order=("${nb[@]}" "${bb[@]}" "${sl[@]}"); D=(${order[0]} ${order[1]}); P=(${order[2]} ${order[3]})
    least=99999; for t in ${D[@]} ${P[@]}; do m=$(mins_left ${JOB[$t]}); [ "$m" -lt "$least" ] && least=$m; done
    if [ "$least" -lt 105 ]; then say "4 nodes ready but only $least min left on one of them: not enough for a scored hour"; exit 0; fi
    say "launch C=256: decode ${D[*]} (burst ${BURST[${D[0]}]}${BURST[${D[1]}]}), prefill ${P[*]} (burst ${BURST[${P[0]}]}${BURST[${P[1]}]}), $least min left"
    break
  fi
  sleep 60
done
cd /tmp
export IMAGE=$IMG CONFIG_KEY=kimik3.1-fp4-mi355x-atom-agentic-dspark-disagg SRT_RECIPE=override_2p1d_dp16_c48 \
  PREFILL="${P[0]}:${IP[${P[0]}]} ${P[1]}:${IP[${P[1]}]}" DECODE="${D[0]}:${IP[${D[0]}]} ${D[1]}:${IP[${D[1]}]}" \
  STAGGER_S=30 GSM8K_MIN=0.95 SYNTHETIC_AL=golden GSM8K_N=0 CLIENT=1 PREWARM=0
# New chunk budget: the long-prompt prefill probe goes back on for this config.
V=-mnbt16k
S=$(LOCAL_OVERRIDE=$O/ep-2p8-1d16-c256$V.yaml PREFILL_GATE=1 bash $DRV/launch.sh v2-ep2p-c256$V-1h | grep launched | awk '{print $2}'); say "c256$V $S"
until grep -qE "client exit|FATAL" $S/arm.log 2>/dev/null; do sleep 30; done
if grep -q FATAL $S/arm.log && ! grep -q "arm: client:" $S/arm.log; then
  say "c256$V failed before the client ($(grep FATAL $S/arm.log | head -1 | cut -c1-120)); falling back to the 8192 base"
  bash $DRV/stop.sh $S >/dev/null
  for t in ${D[@]} ${P[@]}; do until ls $RUNNER_DIR/queue-$t/stop-$(basename $S)-*.done >/dev/null 2>&1; do sleep 10; done; done
  sleep 30; V=""
  S=$(LOCAL_OVERRIDE=$O/ep-2p8-1d16-c256.yaml PREFILL_GATE=0 bash $DRV/launch.sh v2-ep2p-c256-1h | grep launched | awk '{print $2}'); say "c256 $S"
  until grep -qE "client exit|FATAL" $S/arm.log 2>/dev/null; do sleep 30; done
fi
say "c256$V done: $(tail -1 $S/arm.log | cut -c1-80)"
grep -q "client exit 0" $S/arm.log || exit 1
least=99999; for t in ${D[@]} ${P[@]}; do m=$(mins_left ${JOB[$t]}); [ -n "$m" ] && [ "$m" -lt "$least" ] && least=$m; done
sleep 30; bash $DRV/stop.sh $S >/dev/null
[ "$least" -lt 100 ] && { say "C=384 skipped: $least min left"; exit 0; }
for t in ${D[@]} ${P[@]}; do until ls $RUNNER_DIR/queue-$t/stop-$(basename $S)-*.done >/dev/null 2>&1; do sleep 10; done; done
sleep 30
S2=$(LOCAL_OVERRIDE=$O/ep-2p8-1d16-c384$V.yaml PREFILL_GATE=0 bash $DRV/launch.sh v2-ep2p-c384$V-1h | grep launched | awk '{print $2}'); say "c384$V $S2"
