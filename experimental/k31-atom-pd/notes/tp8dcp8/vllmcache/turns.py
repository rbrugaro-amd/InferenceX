"""Per-request cache accounting from aiperf profile_export.jsonl (stdlib only).

usage: python3 -I turns.py <profile_export.jsonl> [label]
Groups requests by conversation_id, orders by turn_index, and splits each
request's computed prompt tokens (isl - cached) against the previous turn's
prompt end and output end.
"""
import json, sys, collections, statistics as st

path = sys.argv[1]
label = sys.argv[2] if len(sys.argv) > 2 else path
recs = []
with open(path) as f:
    for line in f:
        d = json.loads(line)
        md, m = d.get("metadata", {}), d.get("metrics", {})
        if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"):
            continue
        g = lambda k: (m.get(k) or {}).get("value")
        isl, osl, cached = g("input_sequence_length"), g("output_sequence_length"), g("usage_prompt_cache_read_tokens")
        if isl is None or cached is None:
            continue
        recs.append(dict(conv=md.get("conversation_id"), turn=md.get("turn_index"), isl=isl, osl=osl or 0,
                         cached=cached, start=md.get("request_start_ns"), depth=md.get("agent_depth"),
                         kind=md.get("source_kind")))
print(f"== {label}: {len(recs)} profiling records")
isl = sum(r["isl"] for r in recs); cached = sum(r["cached"] for r in recs)
print(f"ISL sum {isl/1e6:.1f}M mean {isl/len(recs):.0f}; cached {cached/1e6:.1f}M ({cached/isl:.1%}); "
      f"computed {(isl-cached)/1e6:.1f}M = {(isl-cached)/len(recs):.0f}/req")
conv = collections.defaultdict(list)
for r in recs:
    conv[r["conv"]].append(r)
cls = collections.Counter(); tok = collections.Counter()
first_turn = []
for c, rs in conv.items():
    rs.sort(key=lambda r: (r["turn"], r["start"]))
    prev = None
    for r in rs:
        comp = r["isl"] - r["cached"]
        if prev is None or r["turn"] != prev["turn"] + 1:
            k = "first_or_gap"
        else:
            p_end_prompt = prev["isl"]; p_end_out = prev["isl"] + prev["osl"]
            new = r["isl"] - p_end_out          # new tokens beyond prev output
            if new < 0:
                k = "shrunk"                     # context reset / compaction
            elif r["cached"] >= p_end_out - 1280:
                k = "hit_through_prev_output"
            elif r["cached"] >= p_end_prompt - 1280:
                k = "hit_to_prev_prompt_end"
            elif r["cached"] >= 0.5 * p_end_prompt:
                k = "hit_partial_prefix"
            else:
                k = "hit_little"
            if new >= 0:
                tok["new_beyond_prev_out"] += new
                tok["prev_out"] += prev["osl"]
        cls[k] += 1
        tok["computed_" + k] += comp
        tok["isl_" + k] += r["isl"]
        prev = r
n = len(recs)
for k, v in cls.most_common():
    print(f"  {k:26s} req {v:6d} ({v/n:5.1%})  computed {tok['computed_'+k]/1e6:7.1f}M ({tok['computed_'+k]/max(v,1):8.0f}/req)  isl mean {tok['isl_'+k]/max(v,1):8.0f}")
print(f"  continuation turns: new tokens beyond prev output {tok['new_beyond_prev_out']/1e6:.1f}M, prev outputs {tok['prev_out']/1e6:.1f}M")
