source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
t=$W/src/atom-k31-tp8-pd-finish
docker run --rm --network host --ipc host --shm-size 8g --security-opt seccomp=unconfined --device /dev/kfd --device /dev/dri --group-add video -e HIP_VISIBLE_DEVICES=0 \
  -v /shared_nfs:/shared_nfs -v $t/atom:/app/ATOM/atom:ro -v $t:/t:ro -e PYTHONDONTWRITEBYTECODE=1 \
  --entrypoint bash $IMG_NIGHTLY -c "python3 -m pytest --version >/dev/null 2>&1 || pip install -q pytest >/dev/null 2>&1
    cd /t && timeout 900 python3 -m pytest -q -p no:cacheprovider -rfE tests/test_replayssm_host_prefill_park.py tests/test_kda_host_cu_seqlens.py 2>&1 | tail -12"
