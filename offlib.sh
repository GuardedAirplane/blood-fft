# offlib.sh VERSION GROUPING : benchmark library without link-time optimization. GROUPING 0: as shipped, s: the static library, else: namespace renamed
T=$(cd "$(dirname "$0")" && pwd); t=${1:?} g=${2:?}; o="$T/o/lib-$t-off-$g"; mkdir -p "$o"; cp -r "$T/o/lib-$t-full-0/blood-workspace" "$o/ws"; rm -rf "$o/ws/.blood"
case $g in 0|s) ;; *) python3 - "$o/ws" $g <<'P'
import sys,re,pathlib
for f in pathlib.Path(sys.argv[1]).rglob("*.blood"):
    if f.is_file(): s=f.read_text(); f.write_text(re.sub(r"\bfft\.real\b","fft.real"+sys.argv[2],s))
P
;; esac
if [ $g = s ]; then
  (cd "$o/ws" && "$REALB" build probe --release --opt 3 --emit staticlib -o "$o/libblood.a" > ../log 2>&1 && "$REALCC" -shared -o "$o/blood.so" -Wl,-all_load "$o/libblood.a" >> ../log 2>&1) || { echo "STATIC LIBRARY FAILED $t"; tail -3 "$o/log"; rm -f "$o/blood.so"; }
else (cd "$o/ws" && "$REALB" build probe --release --opt 3 --lto off --emit cdylib -o "$o/blood.so" > ../log 2>&1) || echo "BUILD FAILED $t off $g"; fi
rm -rf "$o/ws"
