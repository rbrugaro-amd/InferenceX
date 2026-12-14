#!/bin/bash
# check_image_vllm.sh: light checks on a node (runner job), no GPU work. Pulls/tags the reference image if missing
# (prep_vllm_node.sh pull-only), then inside it: versions, router and UMBP binaries, the profiler entry points this
# build has, the RDMA provider the recipe overrides, and whether the ionic devices open with the Spur provider mounted.
source /shared_nfs/rbrugaro/infx_k31_atom/driver/vllm/vllm.env
bash $VDRV/prep_vllm_node.sh pull-only || exit 1
R="docker run --rm --network host --entrypoint bash $VLLM_IMG -c"
echo "== versions"
$R 'export PATH=/opt/runtime-venv/bin:$PATH; python3 -c "import vllm,torch;print(\"vllm\",vllm.__version__,\"torch\",torch.__version__,torch.version.hip)"; vllm-router --version 2>&1 | head -2; which vllm vllm-router python3; ls -la /usr/local/bin/umbp_master /usr/local/bin/umbp_standalone_server; pip list 2>/dev/null | grep -iE "^(vllm|vllm-router|amd-mori|amd_mori|amd-aiter|fastsafetensors|torch) "'
echo "== image env"
docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' $VLLM_IMG | grep -vE '^(PATH|LANG|LC_)' | head -40
echo "== profiler in this build"
$R 'export PATH=/opt/runtime-venv/bin:$PATH; V=$(python3 -c "import vllm,os;print(os.path.dirname(vllm.__file__))"); echo $V
  grep -n "def attach_router" -A10 $V/entrypoints/serve/profile/api_router.py; grep -n "VLLM_TORCH_PROFILER_DIR\|PROMOTE_TORCH" $V/env_override.py | head -5
  grep -n "torch_profiler_dir\|ignore_frontend\|torch_profiler_with_stack" $V/config/profiler.py | head -8
  md5sum $V/entrypoints/serve/profile/api_router.py $V/config/profiler.py $V/profiler/wrapper.py $V/env_override.py
  vllm serve --help=profiler-config 2>/dev/null | head -20 || true'
echo "== same files in the NFS source extract (ext/vllm-kimi-k31-278c367)"
( cd $W/ext/vllm-kimi-k31-278c367/src/vllm && md5sum entrypoints/serve/profile/api_router.py config/profiler.py profiler/wrapper.py env_override.py )
echo "== RDMA provider (recipe mounts the host ionic provider over libibverbs/libionic-rdmav34.so)"
$R 'ls -la /usr/lib/x86_64-linux-gnu/libibverbs/ | grep -i ionic; ls -la /usr/lib/x86_64-linux-gnu/ | grep -i ionic; cat /etc/libibverbs.d/ionic.driver 2>/dev/null'
echo "host: $(ls -la $L | grep -i ionic | awk '{print $NF}' | tr '\n' ' ')"
echo "== ionic devices inside the image with VLLM_IONIC_MOUNT ($VLLM_IONIC_MOUNT)"
docker run --rm --network host --device /dev/infiniband $VLLM_IONIC_MOUNT --entrypoint bash $VLLM_IMG -c \
  'ibv_devices 2>&1 | head -12; ibv_devinfo -d ionic_0 2>&1 | grep -E "hca_id|fw_ver|state|link_layer" | head -5; python3 -c "import mori, os; print(\"mori\", os.path.dirname(mori.__file__))" 2>&1'
echo "== MoRI env knobs (GID / TC / NIC selection)"
$R 'export PATH=/opt/runtime-venv/bin:$PATH; M=$(python3 -c "import mori,os;print(os.path.dirname(mori.__file__))" 2>/dev/null); for f in $(find $M -name "*.so*" 2>/dev/null | head -40); do strings $f 2>/dev/null | grep -oE "^MORI_[A-Z0-9_]*(GID|TC|NIC|DEVICE|IB|SOCKET|IFNAME|PORT|SL)[A-Z0-9_]*$"; done | sort -u | head -40'
echo "== host"
echo "THP $(cat /sys/kernel/mm/transparent_hugepage/enabled); $(grep -E 'MemTotal|MemFree|^Cached' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
df -h /dev/shm | tail -1
docker ps --format '{{.Names}} {{.Image}}'
