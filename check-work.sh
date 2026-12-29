#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
# Exercise the four-worker tile split even on hosts with a wider default pool.
export BLOOD_THREADS="${BLOOD_THREADS:-4}"
echo "BLOOD_THREADS=$BLOOD_THREADS"
case "$(blood -V)" in
    "blood 0.0.26 "*) ;;
    *) echo 'Use the Blood 0.0.26 toolchain.' >&2; exit 1 ;;
esac
python3 scripts/precision.py --check
blood check
blood lint
blood test --release
case "${FFT_MEMORY_TEST:-asan}" in
    asan) blood test --asan ;;
    guard)
        blood test --guard
        blood test --guard=underflow
        ;;
    *) echo 'FFT_MEMORY_TEST must be asan or guard.' >&2; exit 1 ;;
esac
blood test --ubsan
examples=(python3 scripts/examples.py)
if [[ ${FFT_GPU_TEST:-0} == 1 ]]; then examples+=(--gpu); fi
if [[ ${FFT_WIDE_TEST:-0} == 1 ]]; then
    (cd wide && blood check && blood lint && blood test --release && blood test --ubsan)
    examples+=(--wide)
fi
"${examples[@]}"
python3 scripts/bindings.py
python3 scripts/reference.py "$@"
