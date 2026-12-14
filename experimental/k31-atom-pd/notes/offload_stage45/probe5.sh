# READ-ONLY: per-thread CPU sampling and current syscall per thread; py-spy only in --nonblocking mode (no ptrace stop).
docker exec -i infx-prefill0 bash -s <<'IN'
which py-spy || ls /opt/venv/bin/py-spy 2>/dev/null
declare -A R=([375]=0 [726]=1 [1040]=2 [1298]=3 [1618]=4 [1940]=5 [2268]=6 [2520]=7)
snap(){ for p in "${!R[@]}"; do for t in /proc/$p/task/*; do echo "$p $(basename $t) $(awk '{print $14+$15, $3, $39}' $t/stat 2>/dev/null)"; done; done; }
snap > /tmp/s1; sleep 5; snap > /tmp/s2
python3 - <<'PY'
R={375:0,726:1,1040:2,1298:3,1618:4,1940:5,2268:6,2520:7}
a={};b={}
for f,d in (("/tmp/s1",a),("/tmp/s2",b)):
    for l in open(f):
        x=l.split()
        if len(x)>=5: d[(int(x[0]),int(x[1]))]=(int(x[2]),x[3],x[4])
by={}
for k,v in b.items():
    if k in a: by.setdefault(k[0],[]).append(((v[0]-a[k][0])/5.0, k[1], v[1], v[2]))
for p in sorted(by,key=lambda p:R[p]):
    L=sorted(by[p],reverse=True)
    main=[x for x in L if x[1]==p][0]
    busy=sum(1 for x in L if x[0]>50)
    print("rank",R[p],"pid",p,"threads",len(L),"busy>50%%:",busy,"main%%=%.0f"%main[0],"top:",["%d:%.0f%%%s@cpu%s"%(t,c,s,cpu) for c,t,s,cpu in L[:6]])
PY
for i in 1 2 3; do for p in 726 1618 1940; do echo "--- dump $i pid $p"; timeout 20 py-spy dump --nonblocking --pid $p 2>&1 | grep -v "^ *$" | grep -E "Thread|save|store|from_gpu|synchron|wait|_do_save|pipeline|copy_|pack|allocate|evict|process_tokens|forward|recv|poll|sleep|query" | head -60; done; sleep 2; done
rm -f /tmp/s1 /tmp/s2
IN
