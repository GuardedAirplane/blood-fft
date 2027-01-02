#!/bin/bash
# check30.sh REPO COMMIT : tests and reference comparisons of the candidate
T=$(cd "$(dirname "$0")" && pwd); rm -rf "${T:?}/chk"; mkdir "$T/chk"; git -C "${1:?}" archive "${2:?}" | tar x -C "$T/chk"; cd "$T/chk" || exit 1; export PYTHONDONTWRITEBYTECODE=1
r() { "$@" > "$T/chk.log" 2>&1; echo "$* : exit $? : $(grep -v '^$' "$T/chk.log" | tail -1 | cut -c1-160)"; }
r python3 scripts/precision.py --check; r blood check; r blood lint; r blood test --release; r blood test --asan; r blood test --ubsan; r python3 scripts/reference.py
