#!/usr/bin/env bash
# Install the tested Linux x86-64 releases in a disposable directory.
set -euo pipefail
cd "$(dirname "$0")/.."
tools=$(mktemp -d)
trap 'rm -rf -- "$tools"' EXIT
fetch() {
    curl -fsSL --retry 3 "$1" -o "$tools/$2"
    echo "$3  $tools/$2" | sha256sum --check
}

fetch https://github.com/anomalyco/blood/releases/download/v0.0.26/blood-0.0.26-linux-x86_64.tar.gz \
    blood.tar.gz 48d8559540831112ae35d5699db990eec5176566eee8e3ac29505fd34e62c1e6
mkdir "$tools/blood"
tar xf "$tools/blood.tar.gz" -C "$tools/blood"

# The LLVM release uses a 1 GiB zstd window. Extract just the drivers, linker,
# resource headers and compiler runtimes used by Blood and the sanitizers.
llvm=LLVM-23.1.8-Linux-X64
fetch "https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.8/$llvm.tar.zst" \
    llvm.tar.zst d14d3b1a4aa77813d489e79ea27c9dd8f9d560f6be416ece307dffaf8e3a4c0b
zstd -dc --long=30 "$tools/llvm.tar.zst" | tar -x -C "$tools" \
    "$llvm"/bin/{clang,clang-23,ld.lld,lld,wasm-ld,llvm-ar,llvm-symbolizer} "$llvm/lib/clang"
rm "$tools/llvm.tar.zst"

fetch https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.15.3%2B20261215-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz \
    python.tar.gz 8b24d2ebd7326059c68fabc9101526523421fc54b3a56e89e77b113111677da5
tar xf "$tools/python.tar.gz" -C "$tools"
fetch https://github.com/oven-sh/bun/releases/download/bun-v1.5.0/bun-linux-x64.zip \
    bun.zip a88270d43012c3dd0bf41f1977af753851c383b179c889ae1dba822c43533b8e
unzip -q "$tools/bun.zip" -d "$tools"

export PATH="$tools/blood:$tools/$llvm/bin:$tools/python/bin:$tools/bun-linux-x64:$PATH"
# Blood can select a system Clang for WebAssembly even with this PATH.
export BLOOD_CC="$tools/$llvm/bin/clang"
python3 -m pip install --disable-pip-version-check --only-binary=:all: --require-hashes -r /dev/stdin <<'REQ'
numpy==2.5.5 --hash=sha256:9c3e1ac3cd5d3329f4d38709ff4c21f0621bbe8779c094d6de8ec8347246fcdc
REQ
blood -V
clang --version
wasm-ld --version
python3 -V
node -v
bun -v
./check-work.sh --wasm node bun
