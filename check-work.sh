#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "$(blood -V)" in
    "blood 0.0.22 "*) ;;
    *) echo 'Use the Blood 0.0.22 toolchain.' >&2; exit 1 ;;
esac
blood check
blood lint
blood test --release
blood test --asan
blood test --ubsan
