#!/usr/bin/env python3
"""req_table.py <run_dir> <out.json>: one row per measured request from results/conc_64/aiperf_artifacts/profile_export.jsonl,
with the decode instance attributed (ATOM only: decode{0,1}/server.log 'Request N arrived, input tokens: X' matched on the
server-reported prompt tokens and time), plus the per-chunk arrival times (relative to the run's first measured start).
Row: t0 (s, request start), ttft, lat (ms), osl, isl, cached, itl (aiperf, ms), tt2t (ms), inst (0/1/-1), chunks
(list of absolute chunk times in s, first = first token). Stdlib only; streams the jsonl."""
import bisect, collections, datetime, json, re, sys

run, out = sys.argv[1], sys.argv[2]
rows = []
for line in open(f"{run}/results/conc_64/aiperf_artifacts/profile_export.jsonl"):
    r = json.loads(line); md = r["metadata"]; m = r["metrics"]
    if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"):
        continue
    g = lambda k: (m.get(k) or {}).get("value")
    if g("time_to_first_token") is None or g("request_latency") is None:
        continue
    st = md["request_start_ns"] / 1e9
    ttft = g("time_to_first_token"); ic = g("inter_chunk_latency") or []
    ch = [st + ttft / 1e3]
    for x in ic:
        ch.append(ch[-1] + x / 1e3)
    rows.append(dict(t0=st, ttft=ttft, lat=g("request_latency"), osl=g("output_sequence_length") or 0,
                     isl=g("usage_prompt_tokens") or g("input_sequence_length") or 0,
                     cached=g("usage_prompt_cache_read_tokens") or 0, itl=g("inter_token_latency"),
                     tt2t=g("time_to_second_token"), turn=md.get("turn_index"), kind=md.get("source_kind"), conv=md.get("conversation_id"),
                     inst=-1, ch=ch))
rows.sort(key=lambda x: x["t0"])
T0 = rows[0]["t0"]
day = datetime.datetime.fromtimestamp(T0, datetime.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
RX = re.compile(r"\[atom (\d\d):(\d\d):(\d\d)\] Request \d+ arrived, input tokens: (\d+)")
arr = collections.defaultdict(list)  # isl -> [(t, inst)]
for inst in (0, 1):
    try:
        f = open(f"{run}/decode{inst}/server.log", errors="replace")
    except FileNotFoundError:
        continue
    for line in f:
        if "arrived" not in line:
            continue
        mm = RX.search(line)
        if mm:
            t = day + int(mm[1]) * 3600 + int(mm[2]) * 60 + int(mm[3])
            if t < T0 - 3600:
                t += 86400
            arr[int(mm[4])].append([t, inst, False])
nm = collections.Counter(); off = []
for x in rows:
    cands = [c for c in arr.get(x["isl"], []) if not c[2] and x["t0"] - 2 <= c[0] <= x["t0"] + x["lat"] / 1e3 + 2]
    if not cands:
        nm["none"] += 1; continue
    c = min(cands, key=lambda c: abs(c[0] - x["ch"][0]))
    c[2] = True; x["inst"] = c[1]; off.append(c[0] - x["t0"]); nm["ok" if len(cands) == 1 else "multi"] += 1
for x in rows:
    x["t0"] -= T0; x["ch"] = [round(t - T0, 4) for t in x["ch"]]
json.dump(dict(T0=T0, rows=rows), open(out, "w"))
off.sort()
print(f"{run.split('/')[-1]}: {len(rows)} measured requests, match {dict(nm)}",
      f"arrival - start p10/p50/p90 {off[len(off)//10]:.2f}/{off[len(off)//2]:.2f}/{off[9*len(off)//10]:.2f} s" if off else "")
