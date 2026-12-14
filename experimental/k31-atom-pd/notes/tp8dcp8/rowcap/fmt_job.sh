#!/bin/bash
# fmt_job.sh <tree> <files...>: black (in place) + ruff check on <files> of an ATOM tree, in the nightly image (no GPU).
source /shared_nfs/rbrugaro/infx_k31_atom/driver/spur.env
TREE=$1; shift
docker run --rm --network host -v $TREE:/t --entrypoint bash $IMG_NIGHTLY -c "pip install -q black ruff >/dev/null 2>&1
  cd /t && python3 -m black $* 2>&1 | tail -5; python3 -m ruff check --no-cache $* 2>&1 | tail -30
  chown $(id -u):$(id -g) $*"
