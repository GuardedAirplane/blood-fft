// Probe before fetching either build. This module has one void function
// which executes i32.const 0, i8x16.splat, drop. It needs standard SIMD128.
export function selectWasm(simd, scalar) {
  const probe = Uint8Array.of(
    0, 97, 115, 109, 1, 0, 0, 0,
    1, 4, 1, 96, 0, 0,
    3, 2, 1, 0,
    10, 9, 1, 7, 0, 65, 0, 253, 15, 26, 11
  )
  return WebAssembly.validate(probe) ? simd : scalar
}
