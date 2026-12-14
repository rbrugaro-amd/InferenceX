#!/bin/bash
# search.sh: GitHub issue/PR search for the D1 gap note, unauthenticated, 7 s apart. Output: search_out.txt
q() { echo "### $1 :: $2"; curl -s -G "https://api.github.com/search/issues" --data-urlencode "q=repo:$1 is:pr $2" --data-urlencode "per_page=8" \
  | python3 -I -c "import json,sys; d=json.load(sys.stdin); [print(f\"#{i['number']} {i['state']} merged={bool((i.get('pull_request') or {}).get('merged_at'))} {i['updated_at'][:10]} {i['title'][:110]}\") for i in d.get('items',[])] or print(d.get('message','(none)'))"; sleep 7; }
q ROCm/ATOM "prefill cudagraph"
q ROCm/ATOM "piecewise"
q ROCm/ATOM "prefill host overhead"
q ROCm/ATOM "high priority compute stream"
q ROCm/ATOM "kimi attnres allreduce"
q ROCm/ATOM "shortest first"
q ROCm/ATOM "admission prefill"
q ROCm/ATOM "allgather hang"
q ROCm/ATOM "kda verify"
q ROCm/aiter "allreduce attnres"
q ROCm/aiter "sparse mla decode"
q ROCm/aiter "mqa logits fp4"
