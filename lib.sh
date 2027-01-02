#!/bin/bash
# lib.sh VERSION : benchmark library of one version, into o/lib-VERSION
T=$(cd "$(dirname "$0")" && pwd); mkdir -p "$T/o/lib-$1"; cd "$T/s/$1" || exit 1
python3 - "$T/o/lib-$1" > "$T/o/lib-$1.log" 2>&1 <<'P' || echo "LIBRARY FAILED $1"
import sys; from pathlib import Path
sys.path[:0]=["bench/suite","scripts"]
import build
build.blood(Path(sys.argv[1]).resolve(), build.ROOT, "blood", True)
P
