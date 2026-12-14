import re,sys,statistics as st
r=re.compile(r"\[atom (\S+)\] \[OFFLOAD-SAVE-PROF\] rank=(\d+) req=(\d+) toks=(\d+) skip=(\d+) chunks=(\d+) groups=(\d+).*?total_bytes=(\d+).*?pack_ms=([\d.]+) copy_ms=([\d.]+) sync_ms=([\d.]+) transfer_ms=([\d.]+).*?store_ms=([\d.]+) total_ms=([\d.]+)")
def pct(a,p):
    a=sorted(a); return a[min(len(a)-1,int(p*len(a)))] if a else float('nan')
for f in sys.argv[1:]:
    d={}
    for line in open(f,errors='replace'):
        if 'OFFLOAD-SAVE-PROF' not in line: continue
        m=r.search(line)
        if not m: continue
        rk=int(m[2]); ch=int(m[6]); b=int(m[8]); sm=float(m[13]); tm=float(m[14])
        d.setdefault(rk,[]).append((ch,b,sm,tm,float(m[9]),float(m[10]),float(m[11]),float(m[12])))
    print("==",f)
    print("rank   n  GB_tot  totms_sum_s  GBps_agg | 1chunk: n p50ms p90 | >=32ch: n p50ms GBps_p50 | nz_breakdown")
    for rk in sorted(d):
        L=d[rk]; gb=sum(x[1] for x in L)/1e9; ts=sum(x[3] for x in L)/1e3
        one=[x[3] for x in L if x[0]==1]
        big=[x for x in L if x[0]>=32]
        bg=[x[1]/1e9/(x[3]/1e3) for x in big]
        nz=sum(1 for x in L if any(x[4:8]))
        print(f"{rk:4d} {len(L):5d} {gb:7.1f} {ts:10.1f} {gb/ts:8.2f} | {len(one):5d} {pct(one,.5):6.0f} {pct(one,.9):6.0f} | {len(big):5d} {pct([x[3] for x in big],.5):6.0f} {pct(bg,.5):6.2f} | {nz}")
