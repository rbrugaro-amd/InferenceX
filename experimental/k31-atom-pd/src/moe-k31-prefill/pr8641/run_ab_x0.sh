# PR8641 overlay A/B on node 235 (runner x0). Saves per variant; re-runnable (skips variants with a finished log).
set -u
IMG=infx-k31-atom-prefill:main-pp
D=/shared_nfs/rbrugaro/infx_k31_atom/src/moe-k31-prefill/pr8641; L=$D/logs; S=/mnt/m2m_nobackup/rbrugaro/infx_k31/moe_ab
mkdir -p $L $S
source $D/mounts.env   # PREFILL_MOE_KERNEL_MOUNTS
GPU="--device /dev/kfd --device /dev/dri --group-add video --ipc host --network host --security-opt seccomp=unconfined"
ENV="-e AITER_SITUV2_A4W4=1 -e AITER_FLYDSL_STAGE2_FP8=1 -e PYTHONUNBUFFERED=1"
TOK=1800,3500,8139,12000
ts() { date -u +%T; }
echo "[$(ts)] host $(hostname)"
n=0; while docker ps --format '{{.Names}}' | grep -q '^infx-dsa-'; do [ $((n%10)) -eq 0 ] && echo "[$(ts)] waiting for infx-dsa-*"; n=$((n+1)); sleep 60; [ $n -gt 240 ] && { echo "dsa still running after 4h"; exit 3; }; done
echo "[$(ts)] start; infx containers: $(docker ps --format '{{.Names}}' | grep '^infx-' | tr '\n' ' ')"
ab() { # tag overlay(0/1) cfgcsv|-
  local tag=$1 ov=$2 cfg=$3 M="" E=""
  if grep -q '^RESULT.*"token": 12000' $L/ab_$tag.log 2>/dev/null; then echo "[$(ts)] $tag done before"; return; fi
  [ $ov = 1 ] && M="$PREFILL_MOE_KERNEL_MOUNTS"; [ $cfg != - ] && E="-e AITER_CONFIG_FMOE=$cfg"
  docker rm -f infx-moe-ab >/dev/null 2>&1
  timeout 1800 docker run --rm --name infx-moe-ab $GPU --shm-size 64g -v $D:$D -v $S:$S $M $ENV $E -w /app/aiter-test --entrypoint python3 $IMG \
    $D/ab_moe.py $tag $S $TOK > $L/ab_$tag.log 2>&1
  echo "[$(ts)] $tag rc=$?"; grep -E "^RESULT|fused_moe\].*(fallback|FlyDSL)" $L/ab_$tag.log | sort -u | cut -c1-260
}
ab base_img 0 -
ab base_ovl 1 -
for v in v1_noxcd v4_ks2ad1ps v3_ps v5_ks2ps v6_ad1ps v7_ks2ad1 v8_ks3ad1ps v9_xcd2ks2ad1ps v2_xcd2; do ab $v 1 $D/variants/$v.csv; done
echo "[$(ts)] compare vs base_img"
docker run --rm --name infx-moe-cmp -v $D:$D -v $S:$S --entrypoint python3 $IMG $D/compare.py $S base_img base_ovl,v1_noxcd,v2_xcd2,v3_ps,v4_ks2ad1ps,v5_ks2ps,v6_ad1ps,v7_ks2ad1,v8_ks3ad1ps,v9_xcd2ks2ad1ps $TOK 2>&1 | tee $L/compare.txt
# fp32 reference check (tuner --run_config, production op) for base and the PR variants
rc() { # tag overlay cfg
  local M="" E=""; [ $2 = 1 ] && M="$PREFILL_MOE_KERNEL_MOUNTS"; [ $3 != - ] && E="-e AITER_CONFIG_FMOE=$3"
  timeout 1800 docker run --rm --name infx-moe-rc $GPU --shm-size 64g -v $D:$D $M $ENV $E -w /app/aiter-test --entrypoint bash $IMG \
    -c "python3 csrc/ck_gemm_moe_2stages_codegen/gemm_moe_tune.py --mxfp4-flydsl -i $D/../val_shapes.csv -o /tmp/none_tuned_fmoe.csv --run_config 2>&1" > $L/rc_$1.log 2>&1
  echo "[$(ts)] rc_$1 rc=$?"; grep -E "^\(" $L/rc_$1.log | awk -F'|' '{split($1,a,","); print a[1], $(NF-1), $NF}'
  grep -iE "err_ratio|logits_diff|mismatch|checkAllclose|max_delta" $L/rc_$1.log | head -12
}
rc base_img 0 -
for v in v4_ks2ad1ps v3_ps v8_ks3ad1ps; do rc $v 1 $D/variants/$v.csv; done
chmod -R a+rwX $D/logs 2>/dev/null; echo "[$(ts)] done"
