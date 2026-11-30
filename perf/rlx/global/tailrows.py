"""The batches that end in the last T seconds of one E-step. usage: tailrows.py refine.log estep T"""
import sys
rows=[]
for ln in open(sys.argv[1], errors="replace"):
    if ln.startswith("TTB "):
        f=ln.split()
        if len(f)==9: rows.append([float(f[1]),float(f[2])]+f[3:])
rows.sort(); segs,cur,end=[],[],None
for r in rows:
    if end is not None and r[0]-end>2.0: segs.append(cur); cur=[]
    cur.append(r); end=max(end or 0,r[0]+r[1])
segs.append(cur); segs=[g for g in segs if len(g)>=100]
g=segs[int(sys.argv[2])-1]; b=max(r[0]+r[1] for r in g); T=float(sys.argv[3])
t=[r for r in g if r[0]+r[1]>b-T]
print(len(t),"batches end in the last",T,"s; busy chip-s",round(sum(min(r[1],r[0]+r[1]-(b-T)) for r in t),1))
import collections
c=collections.Counter()
for r in t: c[(r[-1], "wide" if float(r[1])>1 else "")]+=1
print(c)
for r in t[:: max(1,len(t)//25)]: print(f"{r[0]-b:8.2f} {r[1]:.3f}", *r[2:])
