"""pair.py CORE SECONDS BITS SHAPES NAME=SO NAME=SO...  Interleaved forward/inverse/pair timings; ratios are first/other (first = main).
Every round rotates the order of the libraries. Prints the median and 10th percentile ratio over rounds."""
import sys, os, time, fcntl, math
from statistics import median
R=os.environ.get("REPO"); sys.path.insert(0, R+"/bench/suite")
core=int(sys.argv[1]); secs=float(sys.argv[2]); bits=int(sys.argv[3])
class Shape(tuple):
    batch=False
    def __eq__(a,b): return tuple(a)==tuple(b) and a.batch==b.batch
    def __hash__(a): return hash((tuple(a),a.batch))
def parse(t):
    v=Shape(map(int,t.lstrip("b").split("x"))); v.batch=t.startswith("b"); return v
shapes=[parse(t) for t in sys.argv[4].split(",")]
workers=int(os.environ.get("WORKERS","1")); interval=float(os.environ.get("INTERVAL","40000"))
cpus=set(map(int,os.environ["CPUS"].split(","))) if "CPUS" in os.environ else {core}
locks=[open(f"/var/tmp/blood-fft-{x}.lock","w") for x in (["mkl-agent-bench"] if max(cpus)>3 else sorted(f"core{i}" for i in cpus if i))]
for x in locks: fcntl.flock(x,fcntl.LOCK_EX)
hasattr(os,'sched_setaffinity') and os.sched_setaffinity(0,cpus)
import ctypes as c, numpy as np, run
libs={}
for a in sys.argv[5:]:
    n,p=a.split("="); libs[n]=c.CDLL(p); 
    if bits==32: libs[n].blood_thread_enter()
import random
rnd=random.Random(core*7919+bits+os.getpid())
_np_empty=np.empty
def aligned(shape,dtype):
    # 64-byte alignment at a random offset within a page
    size=math.prod(shape); w=np.dtype(dtype).itemsize
    raw=_np_empty(size+(8192//w),dtype=dtype); start=((-raw.ctypes.data%4096)//w)+rnd.randrange(64)*(64//w)
    v=raw[start:start+size].reshape(shape); v.fill(np.nan); return v
run.aligned=aligned
libc=c.CDLL(None); libc.malloc.restype=c.c_void_p; libc.malloc.argtypes=[c.c_size_t]; libc.free.argtypes=[c.c_void_p]
def shuffled(*a):
    # move the probe's own allocations around too
    junk=[libc.malloc(rnd.randrange(16,6000)) for _ in range(12)]
    for q in junk[::2]: libc.free(q)
    try: return run.measure(*a)
    finally:
        for q in junk[1::2]: libc.free(q)
names=list(libs); base=names[0]; press=np.ones(1,dtype=np.uint64)
T={(s,n):[] for s in shapes for n in names}; data={}; cnt={}
for s in shapes:
    data[s]=None; size=math.prod(s)
    case=dict(bits=bits,workers=workers,batch=getattr(s,'batch',False))
    data[s]=run.inputs(s,s.batch,bits,5)
    q=4 if size>512 else 512; r=run.measure(libs[base],"blood",case,data[s],press,q,0,0)["ns"][5]/q
    cnt[s]=max(2,int(interval/max(r,1)))   # about 0.6 ms per call
end=time.time()+secs; k=0
while time.time()<end or k<6:
    for s in shapes:
        if k%8==0: data[s]=run.inputs(s,s.batch,bits,5)
        for i in range(len(names)):
            n=names[(i+k)%len(names)]
            ns=shuffled(libs[n],"blood",dict(bits=bits,workers=workers,batch=getattr(s,'batch',False)),data[s],press,cnt[s],0,0)["ns"]
            T[s,n].append([ns[j]/cnt[s] for j in (3,4,5)])
    k+=1
print(f"core {core} f{bits}, {k} rounds; ratio {base}/other for forward inverse pair (median | best-decile)")
q=lambda v:sorted(v)[len(v)//10]
for s in shapes:
    b=T[s,base]; line=f"{('b' if s.batch else '')+'x'.join(map(str,s)):>12} {q([x[2] for x in b]):9.1f}ns"
    for n in names[1:]:
        o=T[s,n]; line+=f"  {n}: "+" ".join(f"{median(x[j]/y[j] for x,y in zip(b,o)):.3f}" for j in range(3))+" | "+" ".join(f"{q([x[j] for x in b])/q([x[j] for x in o]):.3f}" for j in range(3))
    print(line)
