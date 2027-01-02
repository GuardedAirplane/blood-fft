import sys, shutil; from pathlib import Path
src=Path(sys.argv[1]).resolve(); out=Path(sys.argv[2]).resolve(); ctx=sys.argv[3] if len(sys.argv)>3 else "all"
sys.path.insert(0,"scripts")
import consumer
out.mkdir(parents=True,exist_ok=True); f=out/"ws"; shutil.rmtree(f,ignore_errors=True)
consumer.workspace(f,src,parallel=True)
shutil.copytree(src/"dsp",f/"dsp",ignore=shutil.ignore_patterns(".blood"))
w=f/"workspace.blood"; w.write_text(w.read_text().replace('"probe"','"probe", "dsp"'))
p=f/"probe/package.blood"; p.write_text(p.read_text().replace('Dep { name: "fft" }','Dep { name: "fft" }, Dep { name: "fft.dsp" }'))
import re
KINDS={"ta":("Dct1","Dst2","Hartley"),"tb":("Dst3","Dst4","Dct3")}; trig=KINDS.get(ctx[:2])
if trig: ctx="k345"+ctx[2:]
t=Path(__file__).with_name("probe.blood.in" if ctx=="all" or ctx[0]=="k" else "small.blood.in").read_text(); bits=None
if trig:
    for a,b in zip(("Dct2","Dct4","Dst1"),trig): t=t.replace(f"Trig.{a} ",f"Trig.{b}_ ")
    t=t.replace("_ }"," }")
if ctx[0]=="k": # ONEKIND: k0-32, k345-64, ...
    want,bits=ctx[1:].split("-"); ms=list(re.finditer(r"^    (?:\} else )?(?:if kind[^{]*|)\{ *$|^    \}$",t,re.M)); keep=""
    for a,b in zip(ms,ms[1:]):
        ks=re.findall(r"kind == (\d+)",a[0]) or ["8"]
        if want.startswith(ks[0]): keep+=("    if " if not keep else "    } else if ")+" || ".join(f"kind == {k}" for k in ks)+" {\n"+t[a.end()+1:b.start()]
    t=t[:ms[0].start()]+keep+"    } else { return 0 }"+t[ms[-1].end():]; i=t.index("@export"); t=t[i:] if "write_" not in t[i:] else t
code="namespace probe\n\npub fn root() -> u64 { 1 }\n"
for b in ({"only32":(32,),"only64":(64,)}.get(ctx,(32,64)) if not bits else (int(bits),)):
    code+=t.replace("BITS",str(b)).replace("REAL",f"f{b}").replace("MODULE","fft.real.single" if b==32 else "fft.real").replace("DSP","fft.dsp.single" if b==32 else "fft.dsp")
(f/"probe/main.blood").write_text(code); shutil.copyfile(consumer.build(f),out/"probe.so")
