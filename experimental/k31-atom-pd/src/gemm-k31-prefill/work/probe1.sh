source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
hostname; date -u
docker ps --format '{{.Names}} {{.Image}} {{.Status}}'
docker images | grep -E 'infx|k3pd' 
rocm-smi --showmeminfo vram | awk '/Used/{print}' | head -8
rocm-smi --showuse | grep -i 'GPU use' | head -8
nproc; free -g | head -2
