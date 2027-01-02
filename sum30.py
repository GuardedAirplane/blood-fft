"""sum30.py [LIMIT [FILE [GROUP]]] : main against the candidate, mean time over function orders or groupings"""
import re,sys
from statistics import median,mean
lim=float(sys.argv[1]) if len(sys.argv)>1 else .975; d={}; hdr=None; bad=0
for l in open(sys.argv[2] if len(sys.argv)>2 else "result-30.txt"):
    m=re.match(r"LIB (\w+) (\d+)\s+(\S+)\s+[\d.]+ns(.*)",l)
    if m:
        for n,r in re.findall(r"(\w+): (\S+ \S+ \S+) \|",m[4]):
            for k,x in zip(("fwd","inv","pair"),r.split()): d.setdefault((m[1]+" library f"+m[2],k,m[3]),{}).setdefault(n,[]).append(1/float(x))
        continue
    m=re.match(r"## f(\d+) (\S+)\s+\d+ rounds\s+ns\s+(.*)",l)
    if m: ctx="no LTO f"+m[1]+(" "+m[2][:2] if m[2][0]=="t" else ""); hdr=m[3].split(); continue
    f=l.split()
    if "Error" in l or "assert" in l: bad+=1; print("PROBLEM",l.strip()[:150])
    if hdr and len(f)==3+len(hdr) and re.match(r"[a-z]",f[0]):
        try:
            for h,x in zip(hdr,f[3:]): d.setdefault((ctx,f[0],f[1]),{}).setdefault(h,[]).append(1/float(x))
        except ValueError: pass
R={}
for (c,k,n),v in d.items():
    g=sys.argv[3] if len(sys.argv)>3 else ""
    o=[mean(x) for h,x in v.items() if h.startswith("main") and h.endswith(g)]+([1.0] if g in ("","F") else []); w=[mean(x) for h,x in v.items() if h.startswith("new") and h.endswith(g)]
    R.setdefault((c,k),[]).append((mean(o)/mean(w),n,min(o)/min(w)," ".join(f"{mean(o)/x:.2f}" for x in w)))
for (c,k),v in R.items():
    r=[x[0] for x in v]; print(f"{c:18} {k:12} {len(v):3} sizes, median {median(r):.3f}, lowest {min(r):.3f}, below 0.97: {sum(x<.97 for x in r)}, above 1.03: {sum(x>1.03 for x in r)}")
print(f"-- every size below {lim}: mean / best ratio, then each build of the candidate")
for (c,k),v in R.items():
    for r,n,b,e in sorted(v):
        if r<lim: print(f"{c:18} {k:12} {n:>10} {r:.3f} / {b:.3f}   {e}")
# the two builds a user gets without choosing link-time optimization, each against the same build of main
for g,name in (("0","as shipped, no LTO"),("s","static library, no LTO")):
    X={}
    for (c,k,n),v in d.items():
        if c.startswith("off library") and "new"+g in v: X.setdefault((c[12:],k),[]).append(((mean(v["main"+g]) if "main"+g in v else 1.0)/mean(v["new"+g]),n))
    for (c,k),r in sorted(X.items()):
        r.sort(); print(f"{name:24} {c} {k:5} {len(r)} sizes, median {median(x for x,_ in r):.3f}, below 0.97: {sum(x<.97 for x,_ in r)}; lowest "+" ".join(f"{n}:{x:.3f}" for x,n in r[:8]))
