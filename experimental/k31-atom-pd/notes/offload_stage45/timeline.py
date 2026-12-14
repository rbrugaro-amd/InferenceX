import re,sys
r=re.compile(r"\[atom (\d+):(\d+):\d+\] \[OFFLOAD-SAVE-PROF\] rank=(\d+) .*?chunks=(\d+).*?total_ms=([\d.]+)")
B=int(sys.argv[2]) if len(sys.argv)>2 else 5
d={}
for l in open(sys.argv[1],errors='replace'):
    if 'SAVE-PROF' not in l: continue
    m=r.search(l)
    if not m: continue
    t=int(m[1])*60+int(m[2]); b=(t//B)*B
    d.setdefault(b,{}).setdefault(int(m[3]),[]).append(float(m[5]))
print("bucket  " + " ".join("r%d(n,p50)"%i for i in range(8)))
for b in sorted(d):
    row=[]
    for k in range(8):
        L=sorted(d[b].get(k,[]))
        row.append("%3d,%5.0f"%(len(L),L[len(L)//2]) if L else "   -     ")
    print("%02d:%02d  "%(b//60%24,b%60)+" ".join(row))
