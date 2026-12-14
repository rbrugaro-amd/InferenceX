import re,sys
rp=re.compile(r"\[OFFLOAD-SAVE-PROF\] rank=(\d+) req=(\d+) toks=(\d+) skip=(\d+) chunks=(\d+).*?total_bytes=(\d+).*?store_ms=([\d.]+) total_ms=([\d.]+)")
rs=re.compile(r"\[req_id=(\d+)\] Stored (\d+) out of total (\d+) tokens\. size: ([\d.]+) GB, cost ([\d.]+) ms.*?offload_time: ([\d.]+) ms, put_time: ([\d.]+) ms")
def pct(a,p):
    a=sorted(a); return a[min(len(a)-1,int(p*len(a)))] if a else float('nan')
for f in sys.argv[1:]:
    pend={}; out={}
    for line in open(f,errors='replace'):
        if 'Stored' in line:
            m=rs.search(line)
            if m: pend.setdefault((m[1],int(m[2])),[]).append((float(m[5]),float(m[6]),float(m[7])))
        elif 'OFFLOAD-SAVE-PROF' in line:
            m=rp.search(line)
            if not m: continue
            k=(m[2],int(m[3])-int(m[4]))
            L=pend.get(k)
            if not L: continue
            sm=float(m[7])
            cand=[i for i,x in enumerate(L) if x[0]<=sm+0.01]
            if not cand: continue
            i=cand[-1]; cost,off,put=L.pop(i)
            out.setdefault(int(m[1]),[]).append((float(m[7])-cost,off,put,float(m[7]),int(m[5])))
    print("==",f)
    print("rank n  store-lmc_p50 p90 | lmc_offload_p50 p90 | put_p50 | store_p50")
    for r in sorted(out):
        L=out[r]
        print(r,len(L),"%.1f %.1f | %.0f %.0f | %.2f | %.0f"%(pct([x[0] for x in L],.5),pct([x[0] for x in L],.9),pct([x[1] for x in L],.5),pct([x[1] for x in L],.9),pct([x[2] for x in L],.5),pct([x[3] for x in L],.5)))
