// Match PX 6 vs PX 5 (or any px_* wasm). usage:
//   node match.js --a px6.wasm|native:./px6[:net] --b px5.wasm --games 40 --ms 100
// Each engine plays both colours of the same opening. Prints score of A.
const fs = require('fs'), cp = require('child_process');
const arg = (k, d) => { const i = process.argv.indexOf('--' + k); return i > 0 ? process.argv[i + 1] : d; };
function wasmEngine(file) {
  const mod = new WebAssembly.Module(fs.readFileSync(file)), imp = {};
  WebAssembly.Module.imports(mod).forEach(d => { (imp[d.module] = imp[d.module] || {})[d.name] = d.name === 'px_now' ? () => performance.now() : () => 0; });
  const ex = new WebAssembly.Instance(mod, imp).exports; if (ex._initialize) ex._initialize(); ex.px_init();
  const io = () => new Int32Array(ex.memory.buffer, ex.px_io(), 8192);
  return {
    search(a) { io().set(a); ex.px_search(); const o = io(); return Array.from(o.slice(0, 7)); },
    make(a, f, t, p) { io().set(a); if (!ex.px_makemove) return null; const ok = ex.px_makemove(f, t, p); return ok ? Array.from(io().slice(0, 69)) : null; },
    status(a) { io().set(a); return ex.px_status(); }
  };
}
function nativeEngine(spec) {
  const [, exe, net] = spec.split(':'); const base = net ? [net] : [];
  const run = (sub, pre, a) => cp.execFileSync(exe, ['abi', sub, ...base], { input: pre.concat(Array.from(a)).join(' ') + '\n' }).toString().trim().split(/\s+/).map(Number);
  return { search: a => run('search', [], a), make(a, f, t, p) { const r = run('make', [f, t, p], a); return r[0] ? r.slice(1) : null; }, status: a => run('status', [], a)[0] };
}
const mk = s => s.startsWith('native:') ? nativeEngine(s) : wasmEngine(s);
const A = mk(arg('a')), B = mk(arg('b')), games = +arg('games', 20), ms = +arg('ms', 100);
const ref = A.make ? A : B;
const start = () => { const a = new Array(100).fill(0), back = [4, 2, 3, 5, 6, 3, 2, 4]; for (let i = 0; i < 8; i++) { a[i] = 8 + back[i]; a[8 + i] = 9; a[48 + i] = 1; a[56 + i] = back[i]; } a[64] = 0; a[65] = 15; a[66] = -1; a[67] = 0; a[68] = 1; return a; };
const key = a => a.slice(0, 67).join(',');
let seed = +arg('seed', 7); const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
function play(white, black, openSeed) {
  let a = start(), hist = [], r0 = seed; seed = openSeed;
  for (let i = 0; i < 8; i++) {   // random opening: ask the reference engine for random legal moves via a weak search
    const io = a.concat(new Array(8192 - a.length).fill(0)); io[69] = 0; io[77] = Math.floor(rnd() * 2e9); io[78] = 0;
    const r = ref.search(io); const n = ref.make(io, r[0], r[1], r[2]); if (!n) break; hist.push(key(a)); a = n.concat(new Array(100 - 69).fill(0));
  }
  seed = r0;
  for (let ply = 0; ply < 300; ply++) {
    const st = ref.status(a.concat(new Array(8192 - a.length).fill(0)));
    if (st === 1) return a[64] === 0 ? -1 : 1;   // side to move mated: 1 = white wins
    if (st) return 0;
    const same = hist.filter(k => k === key(a)).length; if (same >= 2) return 0;
    const reps = []; const n = Math.min(100, a[67], hist.length);
    const io = a.slice(0, 100).concat(new Array(8192 - 100).fill(0));
    (n > 0 ? hist.slice(-n) : []).forEach((k, i) => { const v = k.split(',').map(Number); for (let j = 0; j < 67; j++) io[100 + i * 67 + j] = v[j]; });
    io[78] = n; io[69] = 2; io[70] = ms; io[71] = 64; io[72] = 0; io[77] = Math.floor(rnd() * 2e9);
    const eng = a[64] === 0 ? white : black, r = eng.search(io);
    if (!r[6]) return 0;
    const nx = ref.make(a.slice(0, 100).concat(new Array(8192 - 100).fill(0)), r[0], r[1], r[2]);
    if (!nx) return a[64] === 0 ? -1 : 1;   // illegal move = loss
    hist.push(key(a)); a = nx.concat(new Array(31).fill(0));
  }
  return 0;
}
let sa = 0, w = 0, d = 0, l = 0;
for (let g = 0; g < games; g++) {
  const os = 1000 + (g >> 1) * 17, aw = g % 2 === 0, res = aw ? play(A, B, os) : play(B, A, os), pa = aw ? res : -res;
  sa += pa > 0 ? 1 : pa === 0 ? 0.5 : 0; if (pa > 0) w++; else if (pa < 0) l++; else d++;
  console.log(`game ${g + 1}: ${pa > 0 ? 'A wins' : pa < 0 ? 'B wins' : 'draw'}   total A ${sa}/${g + 1}`);
}
const p = sa / games, elo = p <= 0 || p >= 1 ? (p ? 800 : -800) : -400 * Math.log10(1 / p - 1);
console.log(`RESULT A=${sa}/${games} (+${w} =${d} -${l}) score=${(p * 100).toFixed(1)}% elo=${elo.toFixed(0)}`);
fs.writeFileSync(arg('out', 'match_result.txt'), `${p.toFixed(4)}\n`);
