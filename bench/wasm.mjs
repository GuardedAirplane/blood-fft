// One host clock interval per bulk call, including one plan and its buffers.
import { readFileSync } from 'node:fs'
const modules = process.argv.slice(2).map(path => {
  const e = new WebAssembly.Instance(new WebAssembly.Module(readFileSync(path))).exports
  e.__wasm_call_ctors?.()
  return e
})
const sizes = [32, 64, 96, 256, 480, 960, 997, 1024, 1152, 1536, 4096, 8192, 16384, 65536]
for (let pass = -2; pass < 5; pass++) {
  for (const n of sizes) {
    const count = Math.max(8, Math.floor(262144 / n))
    for (const bits of [32, 64]) {
      for (let j = 0; j < modules.length; j++) {
        const index = (j + pass + modules.length) % modules.length
        const run = modules[index]['trial_' + bits]
        const start = performance.now()
        const result = run(n, count)
        const ns = (performance.now() - start) * 1e6 / count
        if (!(ns > 0 && Math.abs(result - 1) < (bits === 32 ? 2e-5 : 2e-12)))
          throw Error(`Failed f${bits} length ${n} in module ${index}`)
        if (pass >= 0) console.log(JSON.stringify({ pass, n, bits, index, ns }))
      }
    }
  }
}
