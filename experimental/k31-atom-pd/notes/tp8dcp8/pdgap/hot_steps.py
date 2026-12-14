#!/usr/bin/env python3
"""hot_steps.py <extract.pkl> <steps.json>: B=16 steps whose DSA indexer exceeds 2.5 ms (a very long request in the batch) against the other B=16 steps, per kernel: mean ms a step and median us a launch. Stdlib only."""
import pickle,json,sys,bisect,collections,statistics,re
d=pickle.load(open(sys.argv[1],'rb')); st=json.load(open(sys.argv[2]))['steps']
kern=sorted(d['kern']); kts=[k[0] for k in kern]
dec=[x for x in sorted(d['gua']) if x[4]==3 and x[2].startswith('decode[')]
def agg(ids):
    tot=collections.defaultdict(float); dur=collections.defaultdict(list)
    for i in ids:
        a=dec[i]; lo=bisect.bisect_left(kts,a[0]); hi=bisect.bisect_left(kts,a[0]+a[1])
        for k in kern[lo:hi]:
            n=re.sub(r'^void ','',k[2])[:70]; tot[n]+=k[1]/len(ids); dur[n].append(k[1])
    return tot,dur
hot=[x['i'] for x in st if x['b']==16 and x['cat_ms'].get('DSA indexer (logits + top-k + k cache)',0)>2.5]
cold=[x['i'] for x in st if x['b']==16 and x['cat_ms'].get('DSA indexer (logits + top-k + k cache)',0)<2.5]
H,hd=agg(hot); C,cd=agg(cold)
for n in sorted(set(H)|set(C), key=lambda n:-(H.get(n,0)-C.get(n,0)))[:10]:
    print('%8.3f %8.3f %+8.3f  med us %6.1f -> %6.1f  %s'%(C.get(n,0)/1e3,H.get(n,0)/1e3,(H.get(n,0)-C.get(n,0))/1e3, statistics.median(cd.get(n,[0])), statistics.median(hd.get(n,[0])), n))
