#!/bin/bash
# run30.sh REPO COMMIT : the candidate against main in every build mode. Libraries get random function orders, small programs random groupings.
T=$(cd "$(dirname "$0")" && pwd); R=$1; cd "$T"; export PYTHONDONTWRITEBYTECODE=1 BLOOD_THREADS=2 BLOOD_JOBS=2 CCLOG=$T/cc.log
H=${2:?commit}; M=33f77f0; SEEDS="1 2 3"; GROUPS3="a b c" LGROUPS="0 s a b c d e"
git -C "$R" cat-file -e $H || { echo "fetch the branch first"; exit 1; }
rm -rf s o bin; mkdir s o bin; : > cc.log; cc -O1 -shared -fPIC -o stk.so stk.c
one() { mkdir s/$1; git -C "$R" archive $2 | tar x -C s/$1; }; one main $M; one new $H
B=$(command -v blood); export REALB=$B REALCC=$(command -v clang); chmod +x cc/clang
printf '#!/bin/bash\na=(); for x in "$@"; do [ "$x" = full ] && x=${LTO:-full}; a+=("$x"); done\n[ -n "$SYMS" ] && a+=(--symbols)\nexec %s "${a[@]}"\n' "$B" > bin/blood; chmod +x bin/blood; export PATH="$T/bin:$PATH"
cat > one.sh <<'Q'
T=$(cd "$(dirname "$0")" && pwd); t=$1 m=$2 s=$3; w=$T/o/w-$t-$m-$s; cp -r "$T/s/$t" "$w"; ln -sfn "$w" "$T/s/$t-$m-$s"; export LTO=$m BLOOD_CC=$T/cc/clang
if [ $s = 0 ]; then export SYMS=1; else export ORDER=$T/o/order-$t-$m-$s; fi
bash "$T/lib.sh" $t-$m-$s; rm -rf "$w" "$T/s/$t-$m-$s"
Q
for m in full thin; do for t in main new; do echo $t $m 0; done; done | xargs -P 4 -L 1 bash one.sh
for m in full thin; do for t in main new; do python3 - $t $m $SEEDS <<'P'
import sys,subprocess,random
t,m,*S=sys.argv[1:]; n=[l.split()[-1] for l in subprocess.run(["nm",f"o/lib-{t}-{m}-0/blood.so"],capture_output=True,text=True).stdout.splitlines() if len(l.split())==3 and l.split()[1] in "tT"]
for s in S:
    v=sorted(n); random.Random(int(s)).shuffle(v); open(f"o/order-{t}-{m}-{s}","w").write("\n".join(v)+"\n")
P
done; done
for s in $SEEDS; do for m in full thin; do for t in main new; do echo $t $m $s; done; done; done | xargs -P 6 -L 1 bash one.sh
# the whole library without link-time optimization, in the same random groupings
for g in $LGROUPS; do for t in main new; do echo $t $g; done; done | xargs -P 5 -L 1 bash offlib.sh
# small programs without link-time optimization, each with its namespace renamed to change which functions share an object file
cat > small.sh <<'Q'
T=$(cd "$(dirname "$0")" && pwd); t=$1 c=$2; export LTO=off
(cd "$T/s/$t" && python3 "$T/build.py" . "$T/o/$t-$c" $c > "$T/o/$t-$c.log" 2>&1) || { echo "BUILD FAILED $t $c"; exit; }
for g in $3; do o=$T/o/$t.$g-$c; mkdir -p $o; cp -r "$T/o/$t-$c/ws" $o/ws; python3 - $o/ws $g <<'P'
import sys,re,pathlib
for f in pathlib.Path(sys.argv[1]).rglob("*.blood"):
    if f.is_file(): s=f.read_text(); f.write_text(re.sub(r"\bfft\.real\b","fft.real"+sys.argv[2],s))
P
(cd $o/ws && "$REALB" build probe --release --opt 3 --lto off --emit cdylib -o "$o/probe.so" > ../log 2>&1) || echo "BUILD FAILED $t.$g $c"; rm -rf $o/ws; done
Q
for c in k0 k1 k2 k345 k6 k7 k8 ta tb; do for b in 32 64; do for t in main new; do echo "$t $c-$b"; done; done; done | xargs -P 6 -I{} sh -c "bash small.sh {} '$GROUPS3'"
# plan types with full link-time optimization, as group F
for c in k345 k6 k7 k8 ta tb; do for b in 32 64; do for t in main new; do echo "$t $c-$b"; done; done; done | xargs -P 6 -I{} sh -c 'set -- {}; cd s/$1 && LTO=full python3 "$OLDPWD/build.py" . "$OLDPWD/o/$1.F-$2" $2 > "$OLDPWD/o/$1.F-$2.log" 2>&1 || echo "BUILD FAILED $1.F $2"'
# and with thin link-time optimization, the default of a shared library, as group T
for c in k345 k6 k7 k8 ta tb; do for b in 32 64; do for t in main new; do echo "$t $c-$b"; done; done; done | xargs -P 6 -I{} sh -c 'set -- {}; cd s/$1 && LTO=thin python3 "$OLDPWD/build.py" . "$OLDPWD/o/$1.T-$2" $2 > "$OLDPWD/o/$1.T-$2.log" 2>&1 || echo "BUILD FAILED $1.T $2"'
echo "libraries $(ls o/lib-*/blood.so | wc -l) of 30, programs $(ls o/*.?-k*/probe.so | wc -l) of 116, built $(date +%T)"; uptime
LROWS="32 2,4,8,9,11,13,15,16,17,23,25,27,31,32,33,37,40
64 2,4,8,9,11,13,15,16,17,23,25,27,31,32,33,37,40
32 6,10,12,14,18,20,21,22,24,26,28,30,34,35,36,39,42
64 6,10,12,14,18,20,21,22,24,26,28,30,34,35,36,39,42
32 44,48,49,50,52,54,55,56,60,63,64,70,72,75,77,78,80
64 44,48,49,50,52,54,55,56,60,63,64,70,72,75,77,78,80
32 84,90,91,96,97,98,100,101,104,112,120,127,128,149,156,160
64 84,90,91,96,97,98,100,101,104,112,120,127,128,149,156,160
32 188,196,200,211,240,243,250,256,257,312,343,360,486,488,500,509,512
64 188,196,200,211,240,243,250,256,257,312,343,360,486,488,500,509,512
32 303,586,591,594,720,732,750,768,939,997,1000,1001,1009,1024,1040,1215,1458
64 303,586,591,594,720,732,750,768,939,997,1000,1001,1009,1024,1040,1215,1458
32 2048,2187,3000,3125,4093,4095,4096,4950,8192,16384,65536
64 2048,2187,3000,3125,4093,4095,4096,4950,8192,16384,65536
32 b16x16,b16x60,b16x64,b16x100,b16x256,b16x1000,b64x1024
64 b16x16,b16x60,b16x64,b16x100,b16x256,b16x1000,b64x1024
32 5x7,7x9,5x8,9x9,8x9,12x12,15x15,11x13,17x31,9x9x9,5x7x9
64 5x7,7x9,5x8,9x9,8x9,12x12,15x15,11x13,17x31,9x9x9,5x7x9
32 16x16,64x64,60x60,100x100,128x128,256x256,512x512,16x16x16,32x32x32
64 16x16,64x64,60x60,100x100,128x128,256x256,512x512,16x16x16,32x32x32"
: > result-30.txt
for r in 1 2; do for m in full thin off; do l=""; S3=$SEEDS; [ $m = off ] && S3=$LGROUPS; for s in $S3; do [ -e o/lib-main-$m-$s/blood.so ] && [ -e o/lib-new-$m-$s/blood.so ] || continue; l="$l main$s=o/lib-main-$m-$s/blood.so new$s=o/lib-new-$m-$s/blood.so"; done
 rm -f t.*; i=0; while read -r b S; do i=$((i+1)); echo "$i $b $S"; done <<< "$LROWS" > jobs
 for w in 0 1; do ( while read -r i b S; do [ $((i%2)) = $w ] && REPO=$T/s/main WORKERS=1 python3 pair.py 0 ${LSECS:-16} $b $S $l 2>&1 | sed "s/^/LIB $m $b /" > t.$i; done < jobs ) & done; wait; cat t.* >> result-30.txt; done; done
SROWS="0 2,4,8,16,32,64,128,256,512,1024,4096
1 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,20,21,24,25,27,30,31,32,35,40,48,60,64,75,100,120,128,256
2 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37
2 38,39,40,42,44,48,49,50,52,54,55,56,60,63,64,65,66,70,72,75,77,78,80,84,88,90,91,96,97,98,100
2 101,104,110,112,117,119,120,127,128,149,160,188,196,200,243,256,343,360,500,512,586,1000,1024
3,4,5 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,20,22,24,25,26
3,4,5 27,28,30,31,32,33,34,36,39,40,42,48,49,50,52,54,56,60,62,64
3,4,5 66,72,75,80,90,96,100,104,112,120,125,128,160,256,360,512
ta 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,20,22,24,25,26
ta 27,28,30,31,32,33,34,36,39,40,42,48,49,50,52,54,56,60,62,64
ta 66,72,75,80,90,96,100,104,112,120,125,128,160,256,360,512
tb 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,20,22,24,25,26
tb 27,28,30,31,32,33,34,36,39,40,42,48,49,50,52,54,56,60,62,64
tb 66,72,75,80,90,96,100,104,112,120,125,128,160,256,360,512
6 4,8,12,16,20,24,32,48,64,100,128,256,1024
7 4,8,12,16,20,24,28,32,36,40,48,56,60,64,72,80,84,96,100,112,120,128,256,1024
8 4,8,12,16,20,26,32,64,100,128,1000,1024"
V=""; for g in $GROUPS3; do V="$V main.$g new.$g"; done
for r in 1 2; do rm -f t.*; i=0; while read -r k S; do for b in 32 64; do i=$((i+1)); echo "$i $b $k $S"; done; done <<< "$SROWS" > jobs
 for w in 0 1; do ( while read -r i b k S; do [ $((i/2%2)) = $w ] || continue; K=$k C=k${k//,/}; case $k in t?) K=3,4,5 C=$k;; esac; python3 many.py ${SSECS:-16} $b $K $S $C-$b $V > t.$i 2>&1; done < jobs ) & done; wait; cat t.* >> result-30.txt; done
FROWS=$(grep -E '^(3,4,5|ta|tb|6|7|8) ' <<< "$SROWS"); : > result-30f.txt
for r in 1 2; do rm -f t.*; i=0; while read -r k S; do for b in 32 64; do i=$((i+1)); echo "$i $b $k $S"; done; done <<< "$FROWS" > jobs
 for w in 0 1; do ( while read -r i b k S; do [ $((i/2%2)) = $w ] || continue; K=$k C=k${k//,/}; case $k in t?) K=3,4,5 C=$k;; esac; python3 many.py ${FSECS:-8} $b $K $S $C-$b main.F new.F main.T new.T > t.$i 2>&1; done < jobs ) & done; wait; cat t.* >> result-30f.txt; done
echo "=== all modes"; python3 sum30.py; echo "=== plan types with full LTO (labels say no LTO)"; python3 sum30.py .975 result-30f.txt F; echo "=== plan types with thin LTO (labels say no LTO)"; python3 sum30.py .975 result-30f.txt T; uptime
