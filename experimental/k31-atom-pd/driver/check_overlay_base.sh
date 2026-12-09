#!/bin/bash
# check_overlay_base.sh <image> <overlay_dir>...: every non-"new" file in each overlay's BASE_MD5 must match the image.
IMG=$1; shift; rc=0
for d in "$@"; do
  files=$(awk '$1!="new"{print $2}' $d/BASE_MD5 | tr '\n' ' ')
  got=$(docker run --rm --entrypoint bash $IMG -c "cd /app/aiter-test && md5sum $files" 2>&1)
  bad=0; while read -r want f; do [ "$want" = new ] && continue
    [ "$(echo "$got" | awk -v f="$f" '$2==f{print $1}')" = "$want" ] || { echo "BASE MISMATCH $f ($d)"; bad=1; }; done < $d/BASE_MD5
  [ $bad = 0 ] && echo "OK $(wc -l < $d/BASE_MD5) files: $d" || rc=1
done; exit $rc
