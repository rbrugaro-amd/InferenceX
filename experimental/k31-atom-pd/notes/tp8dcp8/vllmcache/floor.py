"""Length-only lower bound on prefill compute for an agentic trace (stdlib).

usage: python3 -I floor.py <profile_export.jsonl> [label]
Continuation turn t of a conversation (turn_index = prev + 1, isl >= prev isl):
  exact floor  = isl_t - isl_{t-1}       (prev prompt fully reusable; prev
                                          output differs from the trace text)
  1280 floor   = isl_t - align_down(isl_{t-1} - 1, 1280)  (vLLM checkpoint grid)
  1024 floor   = isl_t - align_down(isl_{t-1}, 1024)      (LMCache full chunks)
Other requests (first turns, gaps, shrunk contexts) are reported separately.
"""
import json, sys, collections

path = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else path
recs = []
for line in open(path):
    d = json.loads(line); md, m = d["metadata"], d["metrics"]
    if md.get("benchmark_phase") != "profiling" or md.get("was_cancelled"):
        continue
    isl = (m.get("input_sequence_length") or {}).get("value")
    if isl is None:
        continue
    recs.append((md["conversation_id"], md["turn_index"], md["request_start_ns"], isl,
                 (m.get("output_sequence_length") or {}).get("value") or 0, md.get("agent_depth") or 0,
                 (m.get("usage_prompt_cache_read_tokens") or {}).get("value") or 0))
conv = collections.defaultdict(list)
for r in recs:
    conv[r[0]].append(r)
S = collections.Counter(); N = collections.Counter()
hist = collections.Counter()
for rs in conv.values():
    rs.sort(key=lambda r: (r[1], r[2]))
    prev = None
    for r in rs:
        isl = r[3]
        if prev is not None and r[1] == prev[1] + 1 and isl >= prev[3]:
            p = prev[3]
            N["cont"] += 1; S["cont_isl"] += isl; S["cont_comp"] += isl - r[6]
            S["cont_excess1280"] += max(0, (isl - r[6]) - (isl - (p - 1) // 1280 * 1280))
            S["exact"] += isl - p
            S["a1280"] += isl - (p - 1) // 1280 * 1280
            S["a1024"] += isl - p // 1024 * 1024
            S["prev_isl"] += p
            g = isl - p
            hist["<2K" if g < 2048 else "2-8K" if g < 8192 else "8-32K" if g < 32768 else ">=32K"] += 1
        else:
            k = "first" if prev is None else ("shrunk" if prev is not None and isl < prev[3] else "gap")
            N[k] += 1; S[k + "_isl"] += isl; S[k + "_comp"] += isl - r[6]
        prev = r
n = len(recs)
print(f"== {label}: {n} requests, ISL {sum(r[3] for r in recs)/1e6:.1f}M")
c = N["cont"]
print(f"  client computed: cont {S['cont_comp']/1e6:.2f}M ({S['cont_comp']/c:,.0f}/turn, excess over a1280 floor {S['cont_excess1280']/1e6:.2f}M), first {S['first_comp']/1e6:.2f}M, gap {S['gap_comp']/1e6:.2f}M, shrunk {S['shrunk_comp']/1e6:.2f}M")
print(f"  continuation turns {c} ({c/n:.1%}), mean ISL {S['cont_isl']/c:,.0f}, growth histogram {dict(hist)}")
for k in ("exact", "a1280", "a1024"):
    print(f"   floor {k:6s} {S[k]/1e6:7.2f}M  = {S[k]/c:7,.0f}/cont-turn  = {S[k]/n:7,.0f}/request")
for k in ("first", "gap", "shrunk"):
    if N[k]:
        print(f"  {k:7s} {N[k]:5d} ({N[k]/n:.1%}) ISL sum {S[k+'_isl']/1e6:7.1f}M mean {S[k+'_isl']/N[k]:,.0f}")
