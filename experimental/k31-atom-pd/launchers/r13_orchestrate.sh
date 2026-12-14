#!/bin/bash
# R13 orchestration (notes/NEXT_RUN_PLAN_2026-12-12.md). ECC clean on all 4 nodes (amd-smi, 15:45).
# n1 109 10.245.159.200 prefill | n2 202 10.245.144.202 decode0 | n4 163 10.245.150.28 decode1 | n3 136 10.245.149.42 validation
W=/shared_nfs/rbrugaro/infx_k31_atom; cd $W
ok() { grep -q PREP_ALL_OK runner/logs/$1-prep-next.log 2>/dev/null; }
bad() { grep -q "^EXIT [1-9]" runner/logs/$1-prep-next.log 2>/dev/null; }
VSTARTED=0
until ok n1 && ok n2 && ok n4; do
  for r in n1 n2 n4; do bad $r && { echo "$(date -u +%T) prep failed on $r"; exit 1; }; done
  if [ $VSTARTED = 0 ] && ok n3; then
    echo "$(date -u +%T) n3 prepped; starting prefill r6 validation"
    (RUNNER=n3 IP=10.245.149.42 setsid nohup bash notes/tp8dcp8/prefill_r6/validate.sh on > runs/prefill_r6_validate.log 2>&1 < /dev/null &); VSTARTED=1
  fi
  sleep 30; done
echo "$(date -u +%T) n1/n2/n4 prepped; launching R13"
bash runs/r13_launch.sh n1:10.245.159.200 n2:10.245.144.202 n4:10.245.150.28
if [ $VSTARTED = 0 ]; then
  until ok n3 || bad n3; do sleep 30; done
  ok n3 && { echo "$(date -u +%T) starting prefill r6 validation on n3"; RUNNER=n3 IP=10.245.149.42 setsid nohup bash notes/tp8dcp8/prefill_r6/validate.sh on > runs/prefill_r6_validate.log 2>&1 < /dev/null & }
fi
