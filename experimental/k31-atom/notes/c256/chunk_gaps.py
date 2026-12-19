"""chunk_gaps.py <profile_export.jsonl>...: inter-chunk latency distribution over all profiling requests (decode stalls)."""
import json, sys
for f in sys.argv[1:]:
    v = []
    for line in open(f):
        d = json.loads(line)
        if d["metadata"].get("benchmark_phase") != "profiling": continue
        x = d["metrics"].get("inter_chunk_latency"); x = x.get("value") if isinstance(x, dict) else x
        if isinstance(x, list): v += x
    v.sort(); q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
    print(f"{f.split('/runs/')[1].split('/')[0]}: chunks {len(v):,} mean {sum(v)/len(v):.1f} p50 {q(.5):.1f} p90 {q(.9):.1f} p99 {q(.99):.1f} p99.9 {q(.999):.1f} ms; >100 ms {sum(x > 100 for x in v)/len(v):.3%}, >150 ms {sum(x > 150 for x in v)/len(v):.3%}, >300 ms {sum(x > 300 for x in v)/len(v):.4%}")
