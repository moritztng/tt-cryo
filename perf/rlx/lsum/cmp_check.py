import sys
def rd(p):
    d={}
    for l in open(p):
        if l.startswith("particle="):
            kv=dict(x.split("=",1) for x in l.split() if "=" in x); d[kv["particle"]]=kv
    return d
a=rd(sys.argv[1]); b=rd(sys.argv[2])
print("particles", len(a), len(b), "shared", len(set(a)&set(b)))
for k in ("bp_data","bp_weight","parts","XA","AA"):
    P=[p for p in a if p in b]
    n=sum(float(b[p][k])<float(a[p][k]) for p in P); e=sum(float(b[p][k])==float(a[p][k]) for p in P)
    print(k,"closer on",n,"equal on",e,"of",len(P),"worst new %.3g worst old %.3g"%(max(float(b[p][k]) for p in P),max(float(a[p][k]) for p in P)),
          "worst ratio new/old %.3f"%max(float(b[p][k])/float(a[p][k]) for p in P))
