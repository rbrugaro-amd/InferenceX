#!/bin/bash
# profile_trigger_vllm.sh <run_dir>: runner job (queued on the decode0 runner by launch_vllm_1p2d.sh; it only sleeps,
# curls and reads files). Mirrors runs/r7_profile_trigger.sh: waits for the measured hour ("Credit phase start:
# profiling" in client.log), sleeps plan.profile.start_after_s (1500 = 25 min), then one torch-profiler window on decode0
# (20 s) and, after it is flushed, a short one on prefill0 (8 s). vLLM's /start_profile and /stop_profile exist because
# the servers run with --profiler-config profiler=torch (see overrides/vllm-1p2d-c64-repro.yaml). Each rank writes
# <run_dir>/<node>/torch_prof/*.pt.trace.json.gz; trace_check.py then reports size and GPU-kernel counts per file.
# Set NOW=1 to skip the wait (manual window on a running deployment).
source /shared_nfs/rbrugaro/infx_k31_atom/driver/vllm/vllm.env
RUN_DIR=$1; PLAN=$RUN_DIR/plan.json; OUT=$RUN_DIR/profile; mkdir -p $OUT
pj() { python3 -c "import json;p=json.load(open('$PLAN'));print($1)"; }
ip_of() { pj "[n['ip'] for n in p['nodes'] if n['name']=='$1'][0]"; }
say() { echo "$(date -u +%T) $*" | tee -a $OUT/trigger.log; }
START=$(pj "p['profile'].get('start_after_s',1500)"); DS=$(pj "p['profile'].get('decode0_s',20)")
PD=$(pj "p['profile'].get('prefill0_delay_s',60)"); PS=$(pj "p['profile'].get('prefill0_s',8)")
if [ "${NOW:-0}" != 1 ]; then
  until grep -q "Credit phase start: profiling" $RUN_DIR/client.log 2>/dev/null; do
    grep -q "client exit" $RUN_DIR/arm.log 2>/dev/null && { say "client ended before the measured hour"; exit 1; }
    sleep 30
  done
  say "measured hour started; window in $START s"; sleep $START
  # Guard: decode0 at steady batch (vLLM stats line "Running: N reqs" >= min_running_decode0), up to max_extra_wait_s.
  MINR=$(pj "p['profile'].get('min_running_decode0',0)"); XW=$(pj "p['profile'].get('max_extra_wait_s',0)"); t0=$(date +%s)
  while :; do
    n=$(grep -a "Running: " $RUN_DIR/decode0/server.log | tail -1 | grep -oE "Running: [0-9]+" | grep -oE "[0-9]+")
    [ "${n:-0}" -ge "$MINR" ] && { say "decode0 running $n >= $MINR: firing"; break; }
    [ $(( $(date +%s) - t0 )) -ge "$XW" ] && { say "decode0 running ${n:-?} < $MINR after $XW s extra: firing anyway"; break; }
    sleep 15
  done
fi
window() {  # window <node> <seconds>
  local url=http://$(ip_of $1):$VLLM_HTTP_PORT
  before=$(ls $RUN_DIR/$1/torch_prof 2>/dev/null | wc -l)
  say "$1 start_profile: HTTP $(curl -s -o /dev/null -w '%{http_code}' -m 120 -X POST $url/start_profile)"
  sleep $2
  t0=$(date +%s)
  say "$1 stop_profile: HTTP $(curl -s -o /dev/null -w '%{http_code}' -m 1800 -X POST $url/stop_profile) after $(( $(date +%s) - t0 )) s"
  sleep 30   # tensorboard_trace_handler writes on the workers after the call returns
  say "$1 traces: $(( $(ls $RUN_DIR/$1/torch_prof | wc -l) - before )) new files, $(du -sh $RUN_DIR/$1/torch_prof | cut -f1) total"
}
window decode0 $DS
sleep $PD
window prefill0 $PS
python3 $VDRV/trace_check.py $RUN_DIR/decode0/torch_prof $RUN_DIR/prefill0/torch_prof > $OUT/trace_check.txt 2>&1
say "trace check -> $OUT/trace_check.txt: $(tail -1 $OUT/trace_check.txt)"
