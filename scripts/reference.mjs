// Each request encodes a shape, precision, direction and one array of input data.
import { readFileSync, openSync, writeSync, closeSync } from 'node:fs'
import { selectWasm } from '../examples/wasm.mjs'
const [simd, scalar, requests, results, mode] = process.argv.slice(2)
const file = mode === 'scalar' ? scalar : selectWasm(simd, scalar)
// The feature probe and the emitted module must agree in both directions.
if (mode === 'auto' && WebAssembly.validate(readFileSync(simd)) !== (file === simd))
  throw Error('Unexpected SIMD128 support')
const e = new WebAssembly.Instance(new WebAssembly.Module(readFileSync(file))).exports
e.__wasm_call_ctors?.()
const data = readFileSync(requests)
const out = openSync(results, 'w')
let pos = 0
function word() {
  const value = data.readUInt32LE(pos)
  pos += 4
  return value
}
function alloc(bytes) {
  const p = e.blood_alloc(bytes, 16)
  if (!p) throw Error('WASM allocation failed')
  return p
}
function view(p, bytes) {
  return Buffer.from(e.memory.buffer, p, bytes)
}
while (pos < data.length) {
  const rank = word(), bits = word(), inverse = word(), a = word(), b = word()
  const shape = alloc(rank * 8), x = alloc(a), y = alloc(b)
  view(shape, rank * 8).set(data.subarray(pos, pos + rank * 8))
  pos += rank * 8
  const input = data.subarray(pos, pos + a)
  pos += a
  view(x, a).set(input)
  const fn = e['trial_' + (inverse ? 'inverse' : 'forward') + bits]
  if (fn(shape, rank, x, a * 8 / bits, y, b * 8 / bits) !== 1) throw Error('WASM transform failed')
  if (!view(x, a).equals(input)) throw Error('WASM input changed')
  writeSync(out, view(y, b))
  e.blood_free(y, b)
  e.blood_free(x, a)
  e.blood_free(shape, rank * 8)
}
closeSync(out)
console.log(file === simd ? 'simd128' : 'scalar')
