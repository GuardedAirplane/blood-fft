#!/usr/bin/env bash
# Optional peers. Pass the output directory and the CMSIS-DSP source tree.
set -eu
out=$1
dsp=$2
src=$dsp/Source
flags=(-O3 -shared -fPIC -I"$dsp/Include" -I"$dsp/PrivateInclude" -D__GNUC_PYTHON__ -DDISABLEFLOAT16)
if [[ $(uname -m) == arm64 || $(uname -m) == aarch64 ]]; then
    flags+=(-mcpu=native -DARM_MATH_NEON -I"$dsp/Ne10")
    sources=("$src/CommonTables/arm_neon_tables.c"
        "$dsp"/Ne10/{NE10_fft_int16.neonintrinsic,NE10_fft_int32.neonintrinsic,CMSIS_NE10_fft_generic_int32,CMSIS_NE10_fft_generic_int32.neonintrisic}.c)
else
    flags+=(-march=native)
    sources=("$src"/CommonTables/arm_{common_tables,const_structs}.c
        "$src"/TransformFunctions/arm_bitreversal{,2}.c)
fi
for q in q15 q31; do
    defs=(-DCMSIS)
    if [[ $q == q15 ]]; then defs+=(-DQ15); fi
    extra=("$src/TransformFunctions/arm_cfft_${q}.c" "$src/TransformFunctions/arm_cfft_init_${q}.c")
    if [[ $(uname -m) == x86_64 ]]; then extra+=("$src/TransformFunctions/arm_cfft_radix4_${q}.c"); fi
    clang "${flags[@]}" "${defs[@]}" "$(dirname "$0")/peers.c" \
        "${sources[@]}" "${extra[@]}" -o "$out/cmsis_$q.so"
done
if [[ $(uname -sm) == 'Linux x86_64' ]]; then
    gcc -O3 -march=native -fPIC -shared "$(dirname "$0")/peers.c" -lfftw3l -o "$out/long.so"
    gcc -O3 -march=native -fPIC -shared -DQUAD "$(dirname "$0")/peers.c" -lfftw3q -o "$out/quad.so"
fi
