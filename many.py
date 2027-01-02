"""many.py SECONDS BITS KINDS SIZES CTX NAME...  one process, all libraries in turn; ratios main/other (median over rounds)"""
import sys,os,time,random,ctypes as c,numpy as np
from statistics import median
secs=float(sys.argv[1]); bits=int(sys.argv[2]); kinds=list(map(int,sys.argv[3].split(","))); sizes=list(map(int,sys.argv[4].split(","))); ctx=sys.argv[5]; A=sys.argv[6:]
K=["power2","complex","real","dct2","dct4","dst1","convolver","stft","correlation","fresh_fwd","fresh_inv","chain","filter"]
D=os.path.dirname(os.path.abspath(__file__)); dt=np.dtype(f"f{bits//8}"); f={}
for v in A:
    l=c.CDLL(f"{D}/o/{v}-{ctx}/probe.so"); g=getattr(l,f"trial_other_{bits}"); g.restype=c.c_uint32; g.argtypes=[c.c_uint64]*3+[c.c_void_p,c.c_uint64]*3
    try: l.blood_thread_enter()
    except AttributeError: pass
    f[v]=g
sk=c.CDLL(D+'/stk.so').deeper; sk.restype=c.c_uint32; sk.argtypes=[c.c_void_p]+[c.c_uint64]*4+[c.c_void_p,c.c_uint64]*3
lc=c.CDLL(None); lc.malloc.restype=c.c_void_p; lc.malloc.argtypes=[c.c_size_t]; lc.free.argtypes=[c.c_void_p]
rnd=random.Random(os.getpid()); rng=np.random.default_rng(7)
def go(v,k,n,cnt):
    junk=[lc.malloc(rnd.randrange(16,6000)) for _ in range(12)]
    for q in junk[::2]: lc.free(q)
    t=np.zeros(3,np.uint64); o=np.zeros(1,dt); ok=sk(c.cast(f[v],c.c_void_p),16*rnd.randrange(512),k,n,cnt,X[n].ctypes.data,n,t.ctypes.data,3,o.ctypes.data,1)
    for q in junk[1::2]: lc.free(q)
    assert ok==1,(v,k,n); return float(min(t))/cnt
X={n:rng.uniform(-1,1,n).astype(dt) for n in sizes}
cs=[(k,n) for k in kinds for n in sizes if not (k==0 and n&(n-1)) and not (k in(6,7) and n%4) and not (k==8 and n%2)]
cnt={}
for s in cs:  # enough calls for about 0.1 ms, whatever the clock's resolution
    q=2
    while (e:=go(A[0],*s,q)*q)<5e4 and q<1e7: q*=2 if e>1e4 else 8
    cnt[s]=max(2,int(q*1e5/e))
T={(s,v):[] for s in cs for v in A}; end=time.time()+secs; r=0
while time.time()<end or r<8:
    for s in cs:
        for i in range(len(A)): v=A[(i+r)%len(A)]; T[s,v].append(go(v,*s,cnt[s]))
    r+=1
print(f"## f{bits} {ctx}  {r} rounds   ns  "+" ".join(a[-7:] for a in A[1:]))
for s in cs:
    b=T[s,A[0]]; print(f"{K[s[0]]} {s[1]} {sorted(b)[len(b)//10]:.1f} "+" ".join(f"{median(x/y for x,y in zip(b,T[s,v])):.3f}" for v in A[1:]))
