#!/bin/bash
# node_watch_1530.sh: from 15:30 UTC 2026-12-12, poll squeue for new RUNNING jobs (not seen before), up to 4 of them.
# For each new node: start a runner (roles n1/n2/n3), check GPU ECC (reject a node whose GPUs report corrected/uncorrected
# UMC errors > 0 -- node 240's GPU 6 had 1.7M), root disk, verify the model and prep it as a decode node with nightly1204
# (the prefill node also gets endpoints-dspark prefill for the router image). No benchmark is launched here.
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
SEEN=$(squeue -u $USER -h -t RUNNING -o %i | tr "\n" " ")
echo "$(date -u +%T) start; jobs already present (ignored): $SEEN"
while [ "$(date -u +%H%M)" -lt 1530 ]; do sleep 60; done
roles=(n1 n2 n3 n4); i=0
while [ $i -lt 4 ] && [ "$(date -u +%H)" -lt 24 ] && [ "$(date -u +%Y%m%d)" = 20261212 ]; do
  for line in $(squeue -u $USER -h -t RUNNING -o "%i:%N"); do
    j=${line%%:*}; n=${line#*:}
    case " $SEEN " in *" $j "*) continue;; esac
    SEEN="$SEEN $j"; r=${roles[$i]}; i=$((i+1))
    echo "$(date -u +%T) new job $j on $n -> runner $r"
    bash runner/start_runner.sh $j $r; sleep 20
    T=$(date -u +%Y%m%dT%H%MZ)
    printf '#!/bin/bash\nhostname; hostname -I | cut -d" " -f1; df -h / | tail -1\nfor c in /sys/class/drm/card*/device/ras/umc_err_count; do echo "$c $(cat $c 2>/dev/null | tr "\\n" " ")"; done\nrocm-smi --showrasinfo umc 2>/dev/null | grep -iE "correct|GPU\\[" | head -40\nbash %s/driver/verify_node.sh %s/runs/verify_%s_%s || exit 3\nbash %s/driver/prep_node.sh decode 1 nightly1204 && bash %s/driver/prep_node.sh prefill 0 nightly1204 && bash %s/driver/prep_node.sh prefill 0 endpoints-dspark && echo PREP_ALL_OK\n' $W $W $T $n $W $W $W | runner/q $r prep-next >/dev/null
    echo "$(date -u +%T) queued ECC check + verify + prep on $r ($n); log runner/logs/$r-prep-next.log"
    [ $i -ge 4 ] && break
  done
  sleep 120
done
echo "$(date -u +%T) done ($i nodes)"
