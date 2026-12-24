#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
case "$(blood -V)" in
    "blood 0.0.22 "*) ;;
    *) echo 'Use the Blood 0.0.22 toolchain.' >&2; exit 1 ;;
esac
python3 scripts/precision.py --check
blood check
blood lint
blood test --release
case "${RFFT_MEMORY_TEST:-asan}" in
    asan) blood test --asan ;;
    guard)
        blood test --guard
        blood test --guard=underflow
        ;;
    *) echo 'RFFT_MEMORY_TEST must be asan or guard.' >&2; exit 1 ;;
esac
blood test --ubsan
python3 scripts/examples.py
python3 scripts/reference.py "$@"
