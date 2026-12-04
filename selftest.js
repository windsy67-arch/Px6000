// wasm sanity: ABI, perft, a short search. usage: node selftest.js px6.wasm
const fs = require('fs'); const mod = new WebAssembly.Module(fs.readFileSync(process.argv[2])), imp = {};
WebAssembly.Module.imports(mod).forEach(d => { (imp[d.module] = imp[d.module] || {})[d.name] = d.name === 'px_now' ? () => performance.now() : () => 0; });
const ex = new WebAssembly.Instance(mod, imp).exports; if (ex._initialize) ex._initialize(); ex.px_init();
const io = () => new Int32Array(ex.memory.buffer, ex.px_io(), 8192), back = [4, 2, 3, 5, 6, 3, 2, 4];
const set = () => { const a = io(); a.fill(0); for (let i = 0; i < 8; i++) { a[i] = 8 + back[i]; a[8 + i] = 9; a[48 + i] = 1; a[56 + i] = back[i]; } a[64] = 0; a[65] = 15; a[66] = -1; a[67] = 0; a[68] = 1; };
set(); const p3 = ex.px_perft(3), p4 = ex.px_perft(4); console.log('perft', p3, p4);
set(); io()[69] = 2; io()[70] = 300; io()[71] = 64; io()[77] = 1; ex.px_search(); const o = Array.from(io().slice(0, 7)); console.log('search', o);
if (p3 !== 8902 || p4 !== 197281 || !o[6] || o[4] < 5) { console.error('SELFTEST FAILED'); process.exit(1); } console.log('SELFTEST OK');
