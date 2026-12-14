#!/bin/bash
# usage: search.sh repo "terms"...
D=/shared_nfs/rbrugaro/infx_k31_atom/notes/tp8dcp8/tracecmp/up/s
repo=$1; shift
for t in "$@"; do
  q=$(python3 -c "import urllib.parse,sys;print(urllib.parse.quote(sys.argv[1]))" "repo:$repo is:pr $t")
  f="$D/$(echo "$repo-$t" | tr '/ :' '___').json"
  curl -s -D "$f.h" "https://api.github.com/search/issues?q=$q&sort=updated&per_page=30" -o "$f"
  echo "=== $repo | $t | rem=$(grep -i x-ratelimit-remaining "$f.h" | tr -d '\r' | awk '{print $2}')"
  python3 -I -c "
import json,sys
d=json.load(open(sys.argv[1]))
if 'items' not in d: print(d.get('message')); sys.exit()
print('total',d['total_count'])
for i in d['items']:
  pr=i.get('pull_request',{})
  st='merged '+pr['merged_at'][:10] if pr.get('merged_at') else i['state']
  print(f\"  #{i['number']} [{st}] upd {i['updated_at'][:10]} {i['title'][:110]}\")
" "$f"
  sleep 7
done
