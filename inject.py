"""usage: inject.py in.html px6.wasm out.html [--extract5 px5.wasm]  - puts the wasm into <script id="engine6-wasm-b64"> and can dump PX 5 for the match."""
import sys, re, base64
h = open(sys.argv[1], encoding='utf8').read()
if '--extract5' in sys.argv:
    m = re.search(r'id="engine5-wasm-b64">(.*?)</script>', h, re.S); open(sys.argv[sys.argv.index('--extract5') + 1], 'wb').write(base64.b64decode(re.sub(r'\s+', '', m.group(1))))
b64 = base64.b64encode(open(sys.argv[2], 'rb').read()).decode()
h, n = re.subn(r'(<script type="application/octet-stream" id="engine6-wasm-b64">).*?(</script>)', lambda m: m.group(1) + b64 + m.group(2), h, flags=re.S)
assert n == 1, 'engine6 slot not found in the html'
open(sys.argv[3], 'w', encoding='utf8').write(h); print('ok, px6 wasm bytes:', len(b64) * 3 // 4)
