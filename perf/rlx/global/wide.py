"""Batches over 1 s of each E-step: count, chip-s, share of busy, and where they sit. usage: wide.py refine.log"""
import sys
rows=[]
for ln in open(sys.argv[1], errors="replace"):
    if ln.startswith("TTB "):
        f=ln.split()
        if len(f)==9: rows.append((float(f[1]),float(f[2]),int(f[5]),int(f[6]),int(f[7]),int(f[8])))
rows.sort(); segs,cur,end=[],[],None
for r in rows:
    if end is not None and r[0]-end>2.0: segs.append(cur); cur=[]
    cur.append(r); end=max(end or 0,r[0]+r[1])
segs.append(cur); segs=[g for g in segs if len(g)>=100]
for i,g in enumerate(segs,1):
    a=g[0][0]; b=max(r[0]+r[1] for r in g); busy=sum(r[1] for r in g); w=[r for r in g if r[1]>1.0]
    ws=sum(r[1] for r in w); late=sum(r[1] for r in w if r[0]+r[1]>b-0.2*(b-a))
    print(f"estep {i}: span {b-a:.0f} busy {busy:.0f} chip-s; over 1 s: {len(w)} batches {ws:.0f} chip-s ({ws/busy:.2f}), {sum(r[2] for r in w)} particles, in the last fifth {late:.0f}; longest {max((r[1] for r in g)):.1f} s")
