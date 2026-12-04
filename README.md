# PX 6
Mesin C++ NNUE mini untuk ChessPX.
- px6.cpp : engine (NNUE 768 -> 2x128 -> 1, alpha-beta)
- train.py, pxnet.py : training (PyTorch)
- embed.py, inject.py, selftest.js, match.js, check_net.py : build & tes
- chesspx.html : aplikasimu (sudah ada slot PX 6)
- .github/workflows/px6.yml : pipeline otomatis (gen -> train -> wasm -> match vs PX 5)
