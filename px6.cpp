// PX 6 - chess engine: NNUE mini (768 -> 2x128 -> 1, 8 output buckets) + alpha-beta search.
// One file, two targets:
//   * WebAssembly module with the same px_* ABI as PX 1..5 (used by ChessPX)
//   * native tools: perft, bench, gen (self-play data), abi (test protocol), evalfen
// Without a net the engine uses its built-in classical evaluation (also used to bootstrap generation 0).
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
#ifndef __wasm__
#include <stdio.h>
#include <chrono>
#include <string>
#include <vector>
#endif

typedef uint64_t U64; typedef int16_t i16; typedef int32_t i32; typedef uint16_t Move;
#ifndef H
#define H 256
#endif
#define NBK 8
#define INF 32000
#define MATE 31000
#define MAXPLY 96
#define TTBITS 21
enum { P, N, B, R, Q, K, EMPTY = 12 };
#define BIT(s) (1ULL << (s))
#define CTZ(x) __builtin_ctzll(x)
#define POP(x) __builtin_popcountll(x)

#ifdef __wasm__
extern "C" __attribute__((import_module("env"), import_name("px_now"))) double px_now();
#else
extern "C" double px_now() { using namespace std::chrono; return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count(); }
#endif

// ---------------------------------------------------------------- tables
static U64 NA[64], KA[64], PA[2][64], FMk[64], DMk[64], AMk[64], PASS[2][64], FILEM[8];
static uint8_t RT[8][256], CM[64];
static U64 ZP[12][64], ZS, ZC[16], ZE[65];
static int LMRT[64][64];
static U64 rz = 0x9E3779B97F4A7C15ULL, rg = 88172645463325252ULL;
static U64 rndz() { rz ^= rz << 13; rz ^= rz >> 7; rz ^= rz << 17; return rz; }
static U64 rnd() { rg ^= rg << 13; rg ^= rg >> 7; rg ^= rg << 17; return rg; }
static double rnd01() { return (rnd() >> 11) * (1.0 / 9007199254740992.0); }

static void initTables() {
  static bool done = false; if (done) return; done = true;
  const int nd[8][2] = {{1,2},{2,1},{-1,2},{-2,1},{1,-2},{2,-1},{-1,-2},{-2,-1}};
  for (int s = 0; s < 64; s++) {
    int r = s >> 3, f = s & 7;
    for (int i = 0; i < 8; i++) { int rr = r + nd[i][1], ff = f + nd[i][0]; if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) NA[s] |= BIT(rr * 8 + ff); }
    for (int dr = -1; dr <= 1; dr++) for (int df = -1; df <= 1; df++) {
      if (!dr && !df) continue; int rr = r + dr, ff = f + df;
      if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) KA[s] |= BIT(rr * 8 + ff);
    }
    for (int c = 0; c < 2; c++) for (int df = -1; df <= 1; df += 2) {
      int rr = r + (c ? -1 : 1), ff = f + df; if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) PA[c][s] |= BIT(rr * 8 + ff);
    }
    for (int t = 0; t < 64; t++) {
      if (t == s) continue; int tr = t >> 3, tf = t & 7;
      if (tf == f) FMk[s] |= BIT(t);
      if (tr - tf == r - f) DMk[s] |= BIT(t);
      if (tr + tf == r + f) AMk[s] |= BIT(t);
    }
    for (int c = 0; c < 2; c++) for (int t = 0; t < 64; t++) {
      int tr = t >> 3, tf = t & 7; if (abs(tf - f) <= 1 && (c == 0 ? tr > r : tr < r)) PASS[c][s] |= BIT(t);
    }
  }
  for (int f = 0; f < 8; f++) for (int r = 0; r < 8; r++) FILEM[f] |= BIT(r * 8 + f);
  for (int f = 0; f < 8; f++) for (int o = 0; o < 256; o++) {
    int a = 0;
    for (int x = f + 1; x < 8; x++) { a |= 1 << x; if (o >> x & 1) break; }
    for (int x = f - 1; x >= 0; x--) { a |= 1 << x; if (o >> x & 1) break; }
    RT[f][o] = (uint8_t)a;
  }
  for (int c = 0; c < 12; c++) for (int s = 0; s < 64; s++) ZP[c][s] = rndz();
  ZS = rndz(); for (int i = 0; i < 16; i++) ZC[i] = rndz(); for (int i = 1; i < 65; i++) ZE[i] = rndz();
  memset(CM, 15, 64); CM[0] = 13; CM[4] = 12; CM[7] = 14; CM[56] = 7; CM[60] = 3; CM[63] = 11;
  for (int d = 1; d < 64; d++) for (int i = 1; i < 64; i++) LMRT[d][i] = (int)(0.75 + log((double)d) * log((double)i) / 2.25);
}

static inline U64 lineA(U64 occ, U64 mask, int s) {
  U64 b = BIT(s), o = occ & mask;
  U64 fw = o - 2 * b, rv = __builtin_bswap64(__builtin_bswap64(o) - 2 * __builtin_bswap64(b));
  return (fw ^ rv) & mask;
}
static inline U64 rankA(U64 occ, int s) { int r = s >> 3; return (U64)RT[s & 7][(occ >> (r * 8)) & 255] << (r * 8); }
static inline U64 bishopA(U64 o, int s) { return lineA(o, DMk[s], s) | lineA(o, AMk[s], s); }
static inline U64 rookA(U64 o, int s) { return lineA(o, FMk[s], s) | rankA(o, s); }

// ---------------------------------------------------------------- NNUE
struct Net { i16 ftw[768 * H]; i16 ftb[H]; i16 ow[NBK][2 * H]; i32 ob[NBK]; };
static Net NET; static bool useNet = false;
static bool loadNet(const unsigned char* d, size_t n) {   // file hidden size h <= H is zero-padded (old 128 nets still load)
  if (n < 16 || memcmp(d, "PX6N", 4)) return false;
  i32 hd[3]; memcpy(hd, d + 4, 12); int h = hd[1];
  if (hd[0] != 1 || h < 1 || h > H || hd[2] != NBK) return false;
  size_t need = 16 + sizeof(i16) * ((size_t)768 * h + h + (size_t)NBK * 2 * h) + 4 * NBK;
  if (n != need) return false;
  memset(&NET, 0, sizeof(NET)); const unsigned char* q = d + 16;
  for (int i = 0; i < 768; i++) { memcpy(NET.ftw + i * H, q, h * 2); q += h * 2; }
  memcpy(NET.ftb, q, h * 2); q += h * 2;
  for (int b = 0; b < NBK; b++) { memcpy(NET.ow[b], q, h * 2); memcpy(NET.ow[b] + H, q + h * 2, h * 2); q += h * 4; }
  memcpy(NET.ob, q, sizeof(NET.ob));
  useNet = true; return true;
}
#ifdef PX_EMBED_NET
#include "net_data.h"   // const unsigned char px6_net[]; const unsigned int px6_net_len;
#endif

// ---------------------------------------------------------------- position
struct Pos {
  U64 bb[2][6], occ[2], all, key;
  uint8_t mb[64];
  int8_t side, ep; uint8_t castle; int hm, fm;
  alignas(16) i16 acc[2][H];
};
static inline void vacc(i16* a, const i16* w, int sg) {   // a[i] +/-= w[i]  (SIMD when available)
#if defined(__wasm_simd128__)
  for (int i = 0; i < H; i += 8) { v128_t x = wasm_v128_load(a + i), y = wasm_v128_load(w + i); wasm_v128_store(a + i, sg > 0 ? wasm_i16x8_add(x, y) : wasm_i16x8_sub(x, y)); }
#elif defined(__SSE2__)
  for (int i = 0; i < H; i += 8) { __m128i x = _mm_loadu_si128((const __m128i*)(a + i)), y = _mm_loadu_si128((const __m128i*)(w + i)); _mm_storeu_si128((__m128i*)(a + i), sg > 0 ? _mm_add_epi16(x, y) : _mm_sub_epi16(x, y)); }
#else
  if (sg > 0) for (int i = 0; i < H; i++) a[i] += w[i]; else for (int i = 0; i < H; i++) a[i] -= w[i];
#endif
}
static inline void accUpd(Pos& p, int c, int t, int s, int sg) {
  for (int g = 0; g < 2; g++) vacc(p.acc[g], NET.ftw + (((c != g) ? 384 : 0) + t * 64 + (g ? (s ^ 56) : s)) * H, sg);
}
static inline void addP(Pos& p, int c, int t, int s) {
  p.bb[c][t] |= BIT(s); p.occ[c] |= BIT(s); p.all |= BIT(s); p.mb[s] = (uint8_t)(t + 6 * c); p.key ^= ZP[t + 6 * c][s];
  if (useNet) accUpd(p, c, t, s, 1);
}
static inline void remP(Pos& p, int c, int t, int s) {
  p.bb[c][t] &= ~BIT(s); p.occ[c] &= ~BIT(s); p.all &= ~BIT(s); p.mb[s] = EMPTY; p.key ^= ZP[t + 6 * c][s];
  if (useNet) accUpd(p, c, t, s, -1);
}
// io layout (same as PX 1..5): a[0..63] board with a8 = 0 (0 empty, 1..6 = P N B R Q K, +8 black), a[64] turn, a[65] castling bits, a[66] ep target (-1 none)
static void setPos(Pos& p, const int* a) {
  memset(&p, 0, sizeof(p)); memset(p.mb, EMPTY, 64); p.ep = -1;
  if (useNet) for (int g = 0; g < 2; g++) memcpy(p.acc[g], NET.ftb, sizeof(NET.ftb));
  for (int i = 0; i < 64; i++) { int v = a[i]; if (v) addP(p, (v & 8) ? 1 : 0, (v & 7) - 1, i ^ 56); }
  p.side = a[64] ? 1 : 0; p.castle = a[65] & 15; p.ep = a[66] < 0 ? -1 : (int8_t)(a[66] ^ 56); p.hm = a[67]; p.fm = a[68] > 0 ? a[68] : 1;
  if (p.side) p.key ^= ZS; p.key ^= ZC[p.castle] ^ ZE[p.ep + 1];
}
static U64 keyOf(const int* a) {
  U64 k = 0; for (int i = 0; i < 64; i++) { int v = a[i]; if (v) k ^= ZP[((v & 7) - 1) + ((v & 8) ? 6 : 0)][i ^ 56]; }
  if (a[64]) k ^= ZS; int ep = a[66] < 0 ? -1 : (a[66] ^ 56); return k ^ ZC[a[65] & 15] ^ ZE[ep + 1];
}
static void getIO(const Pos& p, int* a) {
  for (int i = 0; i < 64; i++) { int m = p.mb[i ^ 56]; a[i] = m == EMPTY ? 0 : (m % 6) + 1 + (m >= 6 ? 8 : 0); }
  a[64] = p.side; a[65] = p.castle; a[66] = p.ep < 0 ? -1 : (p.ep ^ 56); a[67] = p.hm; a[68] = p.fm;
}
static inline U64 attTo(const Pos& p, int s, int by, U64 occ) {
  return (PA[by ^ 1][s] & p.bb[by][P]) | (NA[s] & p.bb[by][N]) | (KA[s] & p.bb[by][K]) |
         (bishopA(occ, s) & (p.bb[by][B] | p.bb[by][Q])) | (rookA(occ, s) & (p.bb[by][R] | p.bb[by][Q]));
}
static inline bool attacked(const Pos& p, int s, int by) { return attTo(p, s, by, p.all) != 0; }
static inline bool inCheck(const Pos& p) { return attacked(p, CTZ(p.bb[p.side][K]), p.side ^ 1); }

static bool make(Pos& p, Move m) {   // false: the move leaves the own king in check (p is then garbage)
  int f = m & 63, t = (m >> 6) & 63, pr = m >> 12, us = p.side, them = us ^ 1, pt = p.mb[f] % 6;
  p.key ^= ZC[p.castle] ^ ZE[p.ep + 1]; p.hm++;
  if (p.mb[t] != EMPTY) { remP(p, them, p.mb[t] % 6, t); p.hm = 0; }
  else if (pt == P && t == p.ep) { remP(p, them, P, t + (us ? 8 : -8)); p.hm = 0; }
  remP(p, us, pt, f); addP(p, us, pr ? pr : pt, t);
  if (pt == P) p.hm = 0;
  int nep = -1;
  if (pt == K && (t - f == 2 || f - t == 2)) { int rf = t > f ? f + 3 : f - 4, rt = (f + t) / 2; remP(p, us, R, rf); addP(p, us, R, rt); }
  if (pt == P && (t - f == 16 || f - t == 16)) nep = (f + t) / 2;
  p.castle &= CM[f] & CM[t]; p.ep = (int8_t)nep; p.key ^= ZC[p.castle] ^ ZE[nep + 1] ^ ZS; p.side = (int8_t)them; if (us) p.fm++;
  return !attacked(p, CTZ(p.bb[us][K]), them);
}
static void makeNull(Pos& p) { p.key ^= ZE[p.ep + 1] ^ ZS; p.ep = -1; p.side ^= 1; p.hm++; }

static int genMoves(const Pos& p, Move* ml, bool caps) {
  int n = 0, us = p.side, them = us ^ 1; U64 own = p.occ[us], opp = p.occ[them], all = p.all, targ = caps ? opp : ~own;
#define ADD(f, t) ml[n++] = (Move)((f) | ((t) << 6))
#define ADDP(f, t, pr) ml[n++] = (Move)((f) | ((t) << 6) | ((pr) << 12))
  U64 b = p.bb[us][P]; int up = us ? -8 : 8;
  while (b) {
    int f = CTZ(b); b &= b - 1; int r = f >> 3; bool prom = us ? r == 1 : r == 6; int t = f + up;
    U64 cp = PA[us][f] & opp; if (p.ep >= 0 && (PA[us][f] >> p.ep & 1)) cp |= BIT(p.ep);
    while (cp) { int to = CTZ(cp); cp &= cp - 1; if (prom) { ADDP(f, to, 4); ADDP(f, to, 1); ADDP(f, to, 2); ADDP(f, to, 3); } else ADD(f, to); }
    if (!(all >> t & 1)) {
      if (prom) { ADDP(f, t, 4); if (!caps) { ADDP(f, t, 1); ADDP(f, t, 2); ADDP(f, t, 3); } }
      else if (!caps) { ADD(f, t); if ((us ? r == 6 : r == 1) && !(all >> (t + up) & 1)) ADD(f, t + up); }
    }
  }
  for (int t = N; t <= Q; t++) {
    b = p.bb[us][t];
    while (b) {
      int f = CTZ(b); b &= b - 1;
      U64 a = (t == N ? NA[f] : t == B ? bishopA(all, f) : t == R ? rookA(all, f) : (bishopA(all, f) | rookA(all, f))) & targ;
      while (a) { int to = CTZ(a); a &= a - 1; ADD(f, to); }
    }
  }
  int ks = CTZ(p.bb[us][K]); U64 a = KA[ks] & targ;
  while (a) { int to = CTZ(a); a &= a - 1; ADD(ks, to); }
  if (!caps) {
    int base = us * 56;
    if (ks == base + 4) {
      if ((p.castle & (1 << (2 * us))) && !(all & (3ULL << (base + 5))) && !attacked(p, base + 4, them) && !attacked(p, base + 5, them)) ADD(ks, base + 6);
      if ((p.castle & (2 << (2 * us))) && !(all & (7ULL << (base + 1))) && !attacked(p, base + 4, them) && !attacked(p, base + 3, them)) ADD(ks, base + 2);
    }
  }
  return n;
}
static int legalMoves(const Pos& p, Move* out) {
  Move ml[256]; int n = genMoves(p, ml, false), c = 0;
  for (int i = 0; i < n; i++) { Pos q = p; if (make(q, ml[i])) out[c++] = ml[i]; }
  return c;
}
static long long perft(const Pos& p, int d) {
  if (d == 0) return 1; Move ml[256]; int n = genMoves(p, ml, false); long long c = 0;
  for (int i = 0; i < n; i++) { Pos q = p; if (!make(q, ml[i])) continue; c += d == 1 ? 1 : perft(q, d - 1); }
  return c;
}
static inline bool isCap(const Pos& p, Move m) { int t = (m >> 6) & 63; return p.mb[t] != EMPTY || ((p.mb[m & 63] % 6) == P && t == p.ep); }
static bool insuff(const Pos& p) {
  if (p.bb[0][P] | p.bb[1][P] | p.bb[0][R] | p.bb[1][R] | p.bb[0][Q] | p.bb[1][Q]) return false;
  return POP(p.bb[0][N] | p.bb[1][N] | p.bb[0][B] | p.bb[1][B]) <= 1;
}

// ---------------------------------------------------------------- evaluation
static const int MGV[6] = {82, 337, 365, 477, 1025, 0}, EGV[6] = {94, 281, 297, 512, 936, 0};
static int evalClassic(const Pos& p) {
  static const int RB[8] = {0, 2, 5, 12, 26, 50, 90, 0}, PB[8] = {0, 4, 8, 20, 42, 75, 125, 0};
  int mg = 0, eg = 0, ph = 0;
  for (int c = 0; c < 2; c++) {
    int m = 0, e = 0, kat = 0, nat = 0; U64 myp = p.bb[c][P], thp = p.bb[c ^ 1][P], mobA = ~p.occ[c];
    int ek = CTZ(p.bb[c ^ 1][K]); U64 ez = KA[ek] | BIT(ek);
    for (int t = 0; t < 6; t++) {
      U64 b = p.bb[c][t];
      while (b) {
        int s = CTZ(b); b &= b - 1; int r = c ? 7 - (s >> 3) : (s >> 3), f = s & 7, cd = abs(2 * f - 7) + abs(2 * r - 7);
        m += MGV[t]; e += EGV[t]; U64 att = 0; int mob;
        switch (t) {
          case P: {
            m += RB[r]; e += RB[r] * 3 / 2; if ((f == 3 || f == 4) && r <= 4) m += 6;
            if (!(PASS[c][s] & thp)) { m += PB[r]; e += PB[r] * 3 / 2; }
            if (myp & FILEM[f] & ~BIT(s)) { m -= 5; e -= 8; }
            if (!(myp & ((f > 0 ? FILEM[f - 1] : 0) | (f < 7 ? FILEM[f + 1] : 0)))) { m -= 10; e -= 8; }
            break; }
          case N: att = NA[s]; mob = POP(att & mobA); m += (mob - 4) * 4 + 4 * (8 - cd); e += (mob - 4) * 3 + 4 * (8 - cd); ph += 1; break;
          case B: att = bishopA(p.all, s); mob = POP(att & mobA); m += (mob - 6) * 4 + 3 * (8 - cd); e += (mob - 6) * 5 + 3 * (8 - cd); ph += 1; break;
          case R: att = rookA(p.all, s); mob = POP(att & mobA); m += (mob - 7) * 2; e += (mob - 7) * 4; ph += 2;
            if (!(myp & FILEM[f])) m += (thp & FILEM[f]) ? 10 : 20;
            if (r == 6) { m += 15; e += 25; } break;
          case Q: att = bishopA(p.all, s) | rookA(p.all, s); mob = POP(att & mobA); m += (mob - 13); e += (mob - 13) * 2 + 2 * (8 - cd); ph += 4; break;
          case K: {
            m += cd * 4 - 28; e += (8 - cd) * 6;
            U64 f1 = PA[c][s] | (c ? BIT(s) >> 8 : BIT(s) << 8), f2 = c ? f1 >> 8 : f1 << 8;
            m += (POP(myp & f1) * 2 + POP(myp & f2)) * 6; break; }
        }
        if (att & ez) { static const int W[6] = {0, 2, 2, 3, 5, 0}; kat += W[t] * POP(att & ez); nat++; }
      }
    }
    if (POP(p.bb[c][B]) >= 2) { m += 30; e += 45; }
    if (nat >= 2) { int d = kat * kat / 6; m += d > 300 ? 300 : d; }
    int sg = c ? -1 : 1; mg += sg * m; eg += sg * e;
  }
  if (ph > 24) ph = 24;
  int sc = (mg * ph + eg * (24 - ph)) / 24;
  return (p.side ? -sc : sc) + 10;
}
static int evalNet(const Pos& p) {
  int pc = POP(p.all), b = (pc - 2) / 4; if (b > 7) b = 7; if (b < 0) b = 0;
  const i16 *us = p.acc[p.side], *th = p.acc[p.side ^ 1], *w = NET.ow[b]; i32 sum = 0;
#if defined(__wasm_simd128__)
  v128_t z = wasm_i16x8_splat(0), mx = wasm_i16x8_splat(255), s32 = wasm_i32x4_splat(0);
  for (int i = 0; i < H; i += 8) {
    v128_t a = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(us + i), z), mx), c = wasm_i16x8_min(wasm_i16x8_max(wasm_v128_load(th + i), z), mx);
    s32 = wasm_i32x4_add(s32, wasm_i32x4_add(wasm_i32x4_dot_i16x8(a, wasm_v128_load(w + i)), wasm_i32x4_dot_i16x8(c, wasm_v128_load(w + H + i))));
  }
  sum = wasm_i32x4_extract_lane(s32, 0) + wasm_i32x4_extract_lane(s32, 1) + wasm_i32x4_extract_lane(s32, 2) + wasm_i32x4_extract_lane(s32, 3);
#elif defined(__SSE2__)
  __m128i z = _mm_setzero_si128(), mx = _mm_set1_epi16(255), s32 = z;
  for (int i = 0; i < H; i += 8) {
    __m128i a = _mm_min_epi16(_mm_max_epi16(_mm_loadu_si128((const __m128i*)(us + i)), z), mx), c = _mm_min_epi16(_mm_max_epi16(_mm_loadu_si128((const __m128i*)(th + i)), z), mx);
    s32 = _mm_add_epi32(s32, _mm_add_epi32(_mm_madd_epi16(a, _mm_loadu_si128((const __m128i*)(w + i))), _mm_madd_epi16(c, _mm_loadu_si128((const __m128i*)(w + H + i)))));
  }
  i32 t4[4]; _mm_storeu_si128((__m128i*)t4, s32); sum = t4[0] + t4[1] + t4[2] + t4[3];
#else
  for (int i = 0; i < H; i++) {
    int a = us[i]; a = a < 0 ? 0 : a > 255 ? 255 : a; int c = th[i]; c = c < 0 ? 0 : c > 255 ? 255 : c;
    sum += a * w[i] + c * w[H + i];
  }
#endif
  return (int)(((int64_t)(sum + NET.ob[b]) * 400) / (255 * 64));
}
static inline int evalPos(const Pos& p) { return useNet ? evalNet(p) : evalClassic(p); }

// ---------------------------------------------------------------- search
struct TTE { uint32_t key; i16 score, ev; uint16_t mv; int8_t depth; uint8_t flag, age; };
static TTE TT[1 << TTBITS]; static uint8_t curAge = 0;
static const int PV[6] = {100, 320, 330, 500, 900, 20000};
static long long nodes, nodeLimit; static double tStart, tHard; static bool stopF;
static Move killers[MAXPLY + 4][2]; static int histT[2][64][64], evalSt[MAXPLY + 4];
static U64 kst[1024]; static int kn, contempt, rootSide;
static Move cmv[768], excl[MAXPLY + 4]; static int16_t chist[768][768]; static int prevSq[MAXPLY + 4];
static void clearHist() { memset(histT, 0, sizeof(histT)); memset(chist, 0, sizeof(chist)); memset(cmv, 0, sizeof(cmv)); }
static inline void updC(int16_t& h, int d) { h = (int16_t)(h + d - h * (d < 0 ? -d : d) / 16384); }

static inline int toTT(int s, int ply) { return s >= MATE - 200 ? s + ply : s <= -MATE + 200 ? s - ply : s; }
static inline int fromTT(int s, int ply) { return s >= MATE - 200 ? s - ply : s <= -MATE + 200 ? s + ply : s; }
static inline int drawScore(const Pos& p) { return p.side == rootSide ? -contempt : contempt; }
static inline void timeCheck() { if (nodes >= nodeLimit || px_now() - tStart >= tHard) stopF = true; }
static bool isRep(const Pos& p, int ply) {
  int lim = p.hm < kn + ply ? p.hm : kn + ply;
  for (int i = 2; i <= lim; i += 2) if (kst[kn + ply - i] == p.key) return true;
  return false;
}
static bool seeGE(const Pos& p, Move m, int th) {
  int f = m & 63, t = (m >> 6) & 63; int cap = p.mb[t] == EMPTY ? 0 : PV[p.mb[t] % 6];
  if (p.mb[t] == EMPTY && (p.mb[f] % 6) == P && t == p.ep) cap = 100;
  int sw = cap - th; if (sw < 0) return false;
  sw = PV[p.mb[f] % 6] - sw; if (sw <= 0) return true;
  U64 occ = p.all ^ BIT(f) ^ BIT(t); int stm = p.side; int res = 1;
  U64 att = attTo(p, t, 0, occ) | attTo(p, t, 1, occ);
  while (true) {
    stm ^= 1; att &= occ; U64 mine = att & p.occ[stm]; if (!mine) break; res ^= 1;
    U64 x;
    if ((x = mine & p.bb[stm][P])) { if ((sw = 100 - sw) < res) break; occ ^= x & -x; att |= bishopA(occ, t) & (p.bb[0][B] | p.bb[1][B] | p.bb[0][Q] | p.bb[1][Q]); }
    else if ((x = mine & p.bb[stm][N])) { if ((sw = 320 - sw) < res) break; occ ^= x & -x; }
    else if ((x = mine & p.bb[stm][B])) { if ((sw = 330 - sw) < res) break; occ ^= x & -x; att |= bishopA(occ, t) & (p.bb[0][B] | p.bb[1][B] | p.bb[0][Q] | p.bb[1][Q]); }
    else if ((x = mine & p.bb[stm][R])) { if ((sw = 500 - sw) < res) break; occ ^= x & -x; att |= rookA(occ, t) & (p.bb[0][R] | p.bb[1][R] | p.bb[0][Q] | p.bb[1][Q]); }
    else if ((x = mine & p.bb[stm][Q])) { if ((sw = 900 - sw) < res) break; occ ^= x & -x; att |= (bishopA(occ, t) & (p.bb[0][B] | p.bb[1][B] | p.bb[0][Q] | p.bb[1][Q])) | (rookA(occ, t) & (p.bb[0][R] | p.bb[1][R] | p.bb[0][Q] | p.bb[1][Q])); }
    else return (att & ~p.occ[stm]) ? res ^ 1 : res;
  }
  return res;
}
static void scoreMoves(const Pos& p, Move* ml, int* sc, int n, Move ttm, int ply) {
  for (int i = 0; i < n; i++) {
    Move m = ml[i]; int f = m & 63, t = (m >> 6) & 63;
    if (m == ttm) sc[i] = 2000000;
    else if (isCap(p, m) || (m >> 12)) {
      int v = p.mb[t] == EMPTY ? 100 : PV[p.mb[t] % 6]; int a = PV[p.mb[f] % 6];
      sc[i] = (m >> 12) == 4 ? 1100000 : (v * 10 - a / 100) + (seeGE(p, m, 0) ? 1000000 : -100000);
    } else if (m == killers[ply][0]) sc[i] = 900000;
    else if (m == killers[ply][1]) sc[i] = 800000;
    else if (prevSq[ply] >= 0 && m == cmv[prevSq[ply]]) sc[i] = 700000;
    else sc[i] = histT[p.side][f][t] + (prevSq[ply] >= 0 ? chist[prevSq[ply]][p.mb[f] * 64 + t] : 0);
  }
}
static inline Move pick(Move* ml, int* sc, int n, int i) {
  int b = i; for (int j = i + 1; j < n; j++) if (sc[j] > sc[b]) b = j;
  Move m = ml[b]; ml[b] = ml[i]; ml[i] = m; int s = sc[b]; sc[b] = sc[i]; sc[i] = s; return m;
}
static int qsearch(const Pos& p, int alpha, int beta, int ply) {
  nodes++; if ((nodes & 1023) == 0) timeCheck(); if (stopF) return 0;
  if (ply >= MAXPLY - 1) return evalPos(p);
  bool chk = inCheck(p); int best;
  if (!chk) { best = evalPos(p); if (best >= beta) return best; if (best > alpha) alpha = best; } else best = -INF;
  Move ml[256]; int sc[256]; int n = genMoves(p, ml, !chk); scoreMoves(p, ml, sc, n, 0, ply); int legal = 0;
  for (int i = 0; i < n; i++) {
    Move m = pick(ml, sc, n, i);
    if (!chk && !(m >> 12) && !seeGE(p, m, 0)) continue;
    Pos q = p; if (!make(q, m)) continue; legal++;
    int v = -qsearch(q, -beta, -alpha, ply + 1); if (stopF) return 0;
    if (v > best) { best = v; if (v > alpha) { alpha = v; if (v >= beta) break; } }
  }
  if (chk && !legal) return -MATE + ply;
  return best;
}
static int search(const Pos& p, int depth, int alpha, int beta, int ply, bool nullOk) {
  bool pv = beta - alpha > 1;
  if (depth <= 0) return qsearch(p, alpha, beta, ply);
  nodes++; if ((nodes & 1023) == 0) timeCheck(); if (stopF) return 0;
  kst[kn + ply] = p.key;
  if (ply >= MAXPLY - 2) return evalPos(p);
  if (p.hm >= 100 || isRep(p, ply) || insuff(p)) return drawScore(p);
  if (alpha < -MATE + ply) alpha = -MATE + ply; if (beta > MATE - ply - 1) beta = MATE - ply - 1; if (alpha >= beta) return alpha;
  bool chk = inCheck(p); int alpha0 = alpha; Move ex = excl[ply];
  TTE* e = &TT[p.key & ((1 << TTBITS) - 1)]; uint32_t k32 = (uint32_t)(p.key >> 32); Move ttm = 0; bool hit = e->key == k32 && e->flag;
  int tts = 0, ttd = -1, ttf = 0;
  if (hit) {
    ttm = e->mv; tts = fromTT(e->score, ply); ttd = e->depth; ttf = e->flag;
    if (!pv && !ex && ttd >= depth && (ttf == 3 || (ttf == 1 && tts >= beta) || (ttf == 2 && tts <= alpha))) return tts;
  }
  int ev = chk ? -INF : hit ? e->ev : evalPos(p); evalSt[ply] = ev;
  bool improving = !chk && ply >= 2 && ev > evalSt[ply - 2]; int imp = improving ? 1 : 0;
  if (!pv && !chk && !ex) {
    if (depth <= 6 && ev - (85 - 20 * imp) * depth >= beta && ev < MATE - 200) return ev;
    if (depth <= 2 && ev + 250 * depth < alpha) { int v = qsearch(p, alpha - 1, alpha, ply); if (v < alpha) return v; }
    if (nullOk && depth >= 3 && ev >= beta && (p.occ[p.side] & ~(p.bb[p.side][P] | p.bb[p.side][K]))) {
      int Rr = 3 + depth / 4 + ((ev - beta) / 200 < 3 ? (ev - beta) / 200 : 3);
      Pos q = p; makeNull(q); prevSq[ply + 1] = -1; int v = -search(q, depth - 1 - Rr, -beta, -beta + 1, ply + 1, false); if (stopF) return 0;
      if (v >= beta) return v >= MATE - 200 ? beta : v;
    }
  }
  if (!ttm && depth >= 6) depth--;
  Move ml[256]; int sc[256]; int n = genMoves(p, ml, false); scoreMoves(p, ml, sc, n, ttm, ply);
  int best = -INF, mc = 0, qn = 0; Move bm = 0, qt[64]; int ps = prevSq[ply];
  for (int i = 0; i < n; i++) {
    Move m = pick(ml, sc, n, i); if (m == ex) continue;
    bool quiet = !isCap(p, m) && !(m >> 12); int pcs = p.mb[m & 63], mto = (m >> 6) & 63;
    if (!pv && !chk && mc > 0 && best > -MATE + 200) {
      if (quiet) {
        if (depth <= 6 && qn >= (3 + depth * depth) / (2 - imp)) continue;
        if (depth <= 6 && ev + 100 + 90 * depth <= alpha) continue;
        if (depth <= 3 && histT[p.side][m & 63][mto] + (ps >= 0 ? chist[ps][pcs * 64 + mto] : 0) < -2500 * depth) continue;
      } else if (depth <= 6 && !seeGE(p, m, -90 * depth)) continue;
    }
    int sext = 0;
    if (ply > 0 && m == ttm && !ex && depth >= 8 && ttd >= depth - 3 && (ttf & 1) && tts > -MATE + 200 && tts < MATE - 200) {   // singular extension
      int sb = tts - 2 * depth; excl[ply] = m;
      int sv = search(p, (depth - 1) / 2, sb - 1, sb, ply, false); excl[ply] = 0; if (stopF) return 0;
      if (sv < sb) sext = 1; else if (sb >= beta) return sb;
    }
    Pos q = p; if (!make(q, m)) continue; mc++;
    bool gc = inCheck(q); int ext = gc ? 1 : sext, v; prevSq[ply + 1] = pcs * 64 + mto;
    if (mc == 1) v = -search(q, depth - 1 + ext, -beta, -alpha, ply + 1, true);
    else {
      int r = 0;
      if (depth >= 3 && mc > 3 && quiet && !chk) {
        r = LMRT[depth < 63 ? depth : 63][mc < 63 ? mc : 63]; if (pv) r--; if (!improving) r++; if (gc) r--;
        if (m == killers[ply][0] || m == killers[ply][1] || (ps >= 0 && m == cmv[ps])) r--;
        r -= (histT[p.side][m & 63][mto] + (ps >= 0 ? chist[ps][pcs * 64 + mto] : 0)) / 8192;
        if (r < 0) r = 0; if (r > depth - 2) r = depth - 2;
      }
      v = -search(q, depth - 1 + ext - r, -alpha - 1, -alpha, ply + 1, true);
      if (v > alpha && r > 0) v = -search(q, depth - 1 + ext, -alpha - 1, -alpha, ply + 1, true);
      if (v > alpha && v < beta) v = -search(q, depth - 1 + ext, -beta, -alpha, ply + 1, true);
    }
    if (stopF) return 0;
    if (quiet && qn < 64) qt[qn++] = m;
    if (v > best) {
      best = v; bm = m;
      if (v > alpha) {
        alpha = v;
        if (v >= beta) {
          if (quiet) {
            if (killers[ply][0] != m) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m; }
            if (ps >= 0) cmv[ps] = m;
            int bon = depth * depth > 400 ? 400 : depth * depth;
            for (int j = 0; j < qn; j++) {
              int& h = histT[p.side][qt[j] & 63][(qt[j] >> 6) & 63]; int d = qt[j] == m ? bon : -bon;
              h += d - h * (d < 0 ? -d : d) / 16384;
              if (ps >= 0) updC(chist[ps][p.mb[qt[j] & 63] * 64 + ((qt[j] >> 6) & 63)], d);
            }
          }
          break;
        }
      }
    }
  }
  if (!mc) return ex ? alpha0 : chk ? -MATE + ply : drawScore(p);
  if (!ex && (e->key != k32 || e->age != curAge || depth >= e->depth - 3)) {
    e->key = k32; e->score = (i16)toTT(best, ply); e->ev = (i16)(ev == -INF ? 0 : ev); e->mv = bm; e->depth = (int8_t)depth;
    e->flag = best >= beta ? 1 : best > alpha0 ? 3 : 2; e->age = curAge;
  }
  return best;
}

struct Lim { double ms; int depth; long long nodes; };
struct Res { Move m; int score, depth; long long nodes; };
struct RM { Move m; int score; };
static RM rms[256]; static int nrm; static Move iterBest; static int iterScore;

static int rootSearch(const Pos& p, int depth, int alpha, int beta) {
  int best = -INF; iterBest = 0;
  for (int i = 0; i < nrm; i++) {
    Move m = rms[i].m; Pos q = p; prevSq[1] = p.mb[m & 63] * 64 + ((m >> 6) & 63); make(q, m); bool gc = inCheck(q), quiet = !isCap(p, m) && !(m >> 12); int ext = gc ? 1 : 0, v;
    if (i == 0) v = -search(q, depth - 1 + ext, -beta, -alpha, 1, true);
    else {
      int r = 0; if (depth >= 3 && i >= 3 && quiet && !gc) { r = LMRT[depth < 63 ? depth : 63][i < 63 ? i : 63]; if (r > depth - 2) r = depth - 2; if (r < 0) r = 0; }
      v = -search(q, depth - 1 + ext - r, -alpha - 1, -alpha, 1, true);
      if (v > alpha && r > 0) v = -search(q, depth - 1 + ext, -alpha - 1, -alpha, 1, true);
      if (v > alpha && v < beta) v = -search(q, depth - 1 + ext, -beta, -alpha, 1, true);
    }
    if (stopF) return best;
    rms[i].score = v;
    if (v > best) { best = v; iterBest = m; iterScore = v; }
    if (v > alpha) { alpha = v; if (v >= beta) break; }
  }
  return best;
}
static void sortRoot() {
  for (int i = 1; i < nrm; i++) { RM x = rms[i]; int j = i - 1; while (j >= 0 && rms[j].score < x.score) { rms[j + 1] = rms[j]; j--; } rms[j + 1] = x; }
}
static void resetSearch() { memset(killers, 0, sizeof(killers)); for (int s = 0; s < 2; s++) for (int a = 0; a < 64; a++) for (int b = 0; b < 64; b++) histT[s][a][b] /= 2; curAge++; }
static Res think(const Pos& root, const Lim& L) {
  Res R = {0, 0, 0, 0}; Move ml[256]; nrm = 0; int n = legalMoves(root, ml);
  if (!n) return R;
  for (int i = 0; i < n; i++) { rms[i].m = ml[i]; rms[i].score = 0; } nrm = n;
  tStart = px_now(); tHard = L.ms > 0 ? L.ms : 1e18; nodeLimit = L.nodes > 0 ? L.nodes : (1LL << 60); stopF = false; nodes = 0; rootSide = root.side;
  kst[kn] = root.key; prevSq[0] = -1; resetSearch();
  R.m = ml[0]; R.score = evalPos(root); R.depth = 0;
  if (n == 1) { R.nodes = 1; return R; }
  { TTE* e = &TT[root.key & ((1 << TTBITS) - 1)]; if (e->key == (uint32_t)(root.key >> 32) && e->mv) for (int i = 0; i < nrm; i++) if (rms[i].m == e->mv) { rms[i].score = 100000; sortRoot(); break; } }
  int prev = 0, stable = 0; Move lastBest = 0; int maxd = L.depth > MAXPLY - 4 ? MAXPLY - 4 : L.depth;
  for (int d = 1; d <= maxd; d++) {
    int alpha = -INF, beta = INF, w = 25; if (d >= 5) { alpha = prev - w; beta = prev + w; }
    while (true) {
      int v = rootSearch(root, d, alpha, beta); if (stopF) break;
      if (v <= alpha && alpha > -INF) { alpha = v - w * 2 < -INF ? -INF : v - w * 2; w *= 2; if (w > 400) alpha = -INF; }
      else if (v >= beta && beta < INF) { beta = v + w * 2 > INF ? INF : v + w * 2; w *= 2; if (w > 400) beta = INF; }
      else break;
    }
    if (iterBest && (!stopF || iterScore > prev - 1000)) {
      if (!stopF || d == 1 || iterBest != R.m) { R.m = iterBest; R.score = iterScore; }
      if (!stopF) { R.depth = d; prev = iterScore; }
    }
    if (stopF) break;
    sortRoot();
    for (int i = 0; i < nrm; i++) if (rms[i].m == R.m) { RM x = rms[i]; for (int j = i; j > 0; j--) rms[j] = rms[j - 1]; rms[0] = x; break; }
    if (R.m == lastBest) stable++; else { stable = 0; lastBest = R.m; }
    double el = px_now() - tStart;
    if (L.ms > 0 && el > L.ms * (stable >= 3 ? 0.35 : stable >= 1 ? 0.45 : 0.6)) break;
    if ((R.score >= MATE - 120 || R.score <= -MATE + 120) && d >= 8) break;
  }
  R.nodes = nodes; return R;
}

// ---------------------------------------------------------------- ABI
static int IO[8192];
static void skillMove(const Pos& root, int mode, int ms, int depth, double T, double oops, double mateP, Res& out) {
  Move ml[256]; int n = legalMoves(root, ml);
  if (mateP > 0 && rnd01() < mateP) for (int i = 0; i < n; i++) { Pos q = root; make(q, ml[i]); Move t2[256]; if (inCheck(q) && !legalMoves(q, t2)) { out.m = ml[i]; out.score = MATE - 1; out.depth = 1; return; } }
  if (mode == 0 || rnd01() < oops) { out.m = ml[rnd() % n]; out.score = 0; out.depth = 1; return; }
  if (depth < 1) depth = 1;
  tStart = px_now(); tHard = ms > 0 ? ms : 1e18; nodeLimit = 1LL << 60; stopF = false; nodes = 0; rootSide = root.side; kst[kn] = root.key; prevSq[0] = -1; prevSq[1] = -1; resetSearch();
  int sc[256]; int best = -INF, done = 0;
  for (int i = 0; i < n; i++) {
    Pos q = root; make(q, ml[i]); int v = -search(q, depth - 1, -INF, INF, 1, true); if (stopF && i > 0) break; sc[i] = v; done++; if (v > best) best = v;
  }
  if (!done) { out.m = ml[0]; return; }
  double tot = 0, wt[256]; if (T < 1) T = 1;
  for (int i = 0; i < done; i++) { wt[i] = exp((sc[i] - best) / T); tot += wt[i]; }
  double x = rnd01() * tot; int pick = 0; for (int i = 0; i < done; i++) { x -= wt[i]; if (x <= 0) { pick = i; break; } }
  out.m = ml[pick]; out.score = sc[pick]; out.depth = depth; out.nodes = nodes;
}
extern "C" {
#define API __attribute__((visibility("default"), used))
API void px_init() {
  initTables();
#ifdef PX_EMBED_NET
  loadNet(px6_net, px6_net_len);
#endif
  memset(TT, 0, sizeof(TT)); clearHist(); kn = 0;
}
API int* px_io() { return IO; }
API int px_perft(int d) { initTables(); Pos p; setPos(p, IO); return (int)perft(p, d); }
API int px_eval() { initTables(); Pos p; setPos(p, IO); return evalPos(p); }
API int px_status() {   // 0 playing, 1 checkmate (side to move lost), 2 stalemate, 3 insufficient material, 4 fifty-move rule
  initTables(); Pos p; setPos(p, IO); Move ml[256]; int n = legalMoves(p, ml);
  if (!n) return inCheck(p) ? 1 : 2; if (insuff(p)) return 3; if (p.hm >= 100) return 4; return 0;
}
API int px_makemove(int f, int t, int pr) {   // f,t in io squares, pr = 0 or 2..5; updates io in place; 1 = ok
  initTables(); Pos p; setPos(p, IO); Move ml[256]; int n = legalMoves(p, ml);
  for (int i = 0; i < n; i++) if ((ml[i] & 63) == (f ^ 56) && ((ml[i] >> 6) & 63) == (t ^ 56) && (ml[i] >> 12) == (pr ? pr - 1 : 0)) {
    Pos q = p; make(q, ml[i]); getIO(q, IO); return 1;
  }
  return 0;
}
API void px_search() {
  initTables(); Pos root; setPos(root, IO);
  int mode = IO[69], ms = IO[70], depth = IO[71], style = IO[76]; double T = IO[73] / 1000.0, oops = IO[74] / 1000.0, mateP = IO[75] / 1000.0;
  rg ^= (U64)(uint32_t)IO[77] * 2654435761ULL + 1; if (!rg) rg = 1;
  static const int CT[4] = {0, 25, 10, -10}; contempt = CT[style & 3];
  int nr = IO[78] < 100 ? IO[78] : 100; kn = 0; for (int i = 0; i < nr; i++) kst[kn++] = keyOf(&IO[100 + i * 67]);
  Res r = {0, 0, 0, 0};
  Move ml[256]; int n = legalMoves(root, ml);
  if (!n) { IO[6] = 0; return; }
  if (mode == 2) { Lim L = {(double)ms, depth > 0 ? depth : 64, 0}; r = think(root, L); }
  else if (n == 1) r.m = ml[0];
  else skillMove(root, mode, ms, depth, T, oops, mateP, r);
  IO[0] = (r.m & 63) ^ 56; IO[1] = ((r.m >> 6) & 63) ^ 56; IO[2] = (r.m >> 12) ? (r.m >> 12) + 1 : 0;
  IO[3] = r.score; IO[4] = r.depth; IO[5] = (int)(r.nodes > 2000000000LL ? 2000000000LL : r.nodes); IO[6] = 1;
}
}

// ---------------------------------------------------------------- native tools
#ifndef __wasm__
static bool fenToIO(const char* fen, int* a) {
  memset(a, 0, 100 * sizeof(int)); int sq = 0; const char* c = fen;
  for (; *c && *c != ' '; c++) {
    if (*c == '/') continue; if (*c >= '1' && *c <= '8') { sq += *c - '0'; continue; }
    const char* pc = "pnbrqk"; const char* q = strchr(pc, *c >= 'a' ? *c : *c + 32); if (!q || sq > 63) return false;
    a[sq++] = (int)(q - pc) + 1 + (*c >= 'a' ? 8 : 0);
  }
  if (*c == ' ') c++; a[64] = *c == 'b'; while (*c && *c != ' ') c++; if (*c == ' ') c++;
  a[65] = 0; for (; *c && *c != ' '; c++) a[65] |= *c == 'K' ? 1 : *c == 'Q' ? 2 : *c == 'k' ? 4 : *c == 'q' ? 8 : 0;
  if (*c == ' ') c++; a[66] = -1; if (*c >= 'a' && *c <= 'h') { int f = *c - 'a', r = c[1] - '1'; a[66] = (7 - r) * 8 + f; }
  while (*c && *c != ' ') c++; if (*c == ' ') c++; a[67] = atoi(c); while (*c && *c != ' ') c++; a[68] = *c ? atoi(c + 1) : 1; if (a[68] < 1) a[68] = 1;
  return true;
}
static bool loadNetFile(const char* fn) {
  FILE* f = fopen(fn, "rb"); if (!f) return false; std::vector<unsigned char> b; unsigned char t[65536]; size_t n;
  while ((n = fread(t, 1, sizeof t, f)) > 0) b.insert(b.end(), t, t + n); fclose(f); return loadNet(b.data(), b.size());
}
struct Rec { uint8_t b[64]; uint8_t stm, res; int16_t score; };
static void genData(int games, int depth, U64 seed, const char* out) {
  FILE* fo = fopen(out, "wb"); if (!fo) return; rg = seed * 0x9E3779B97F4A7C15ULL + 12345; long long total = 0;
  static const char* start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
  for (int g = 0; g < games; g++) {
    memset(TT, 0, sizeof(TT)); clearHist(); contempt = 0; kn = 0;
    int a[100]; fenToIO(start, a); Pos p; setPos(p, a); std::vector<Rec> recs; int wres = -1, adj = 0, adjSign = 0, dr = 0;
    int nr = 8 + (int)(rnd() % 2);
    for (int i = 0; i < nr; i++) { Move ml[256]; int n = legalMoves(p, ml); if (!n) break; kst[kn++] = p.key; make(p, ml[rnd() % n]); }
    for (int ply = 0; ply < 400 && wres < 0; ply++) {
      Move ml[256]; int n = legalMoves(p, ml);
      if (!n) { wres = inCheck(p) ? (p.side ? 2 : 0) : 1; break; }
      int reps = 0; for (int i = 0; i < kn; i++) if (kst[i] == p.key) reps++;
      if (insuff(p) || p.hm >= 100 || reps >= 2) { wres = 1; break; }
      Lim L = {0, depth, 30000}; Res r = think(p, L); bool chk = inCheck(p);
      int s = r.score;
      if (abs(s) >= 1200 && (adj == 0 || (s > 0) == (adjSign > 0))) { adj++; adjSign = s; } else adj = 0;
      if (adj >= 4) { wres = ((adjSign > 0) == (p.side == 0)) ? 2 : 0; break; }
      if (ply >= 100 && abs(s) <= 8) dr++; else dr = 0; if (dr >= 12) { wres = 1; break; }
      if (!chk && !isCap(p, r.m) && !(r.m >> 12) && abs(s) < 1500 && ply >= 0) {
        Rec c; memcpy(c.b, p.mb, 64); c.stm = (uint8_t)p.side; c.res = 0; c.score = (int16_t)s; recs.push_back(c);
      }
      kst[kn++] = p.key; make(p, r.m);
    }
    if (wres < 0) wres = 1;
    for (auto& c : recs) { c.res = (uint8_t)(c.stm == 0 ? wres : 2 - wres); fwrite(&c, sizeof(Rec), 1, fo); }
    total += (long long)recs.size();
    if ((g + 1) % 50 == 0) { fprintf(stderr, "game %d/%d positions %lld\n", g + 1, games, total); fflush(fo); }
  }
  fclose(fo); fprintf(stderr, "done: %lld positions\n", total);
}
static const char* BENCH[] = {
  "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
  "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
  "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
  "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 w - - 0 8",
  "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 0 9",
  "2r2rk1/1bqnbppp/p2ppn2/1p6/3NPP2/1BN1B3/PPP1Q1PP/2KR3R w - - 0 12"};
int main(int argc, char** argv) {
  initTables(); px_init(); if (argc < 2) { puts("px6: perft|bench|gen|abi|evalfen"); return 0; }
  std::string cmd = argv[1];
  if (cmd == "perft" && argc >= 4) { int a[100]; fenToIO(strcmp(argv[2], "startpos") ? argv[2] : BENCH[0], a); Pos p; setPos(p, a); printf("%lld\n", perft(p, atoi(argv[3]))); }
  else if (cmd == "bench") {
    int d = argc > 2 ? atoi(argv[2]) : 9; if (argc > 3) loadNetFile(argv[3]); long long tn = 0; double t0 = px_now();
    for (auto f : BENCH) { int a[100]; fenToIO(f, a); Pos p; setPos(p, a); memset(TT, 0, sizeof(TT)); kn = 0; Lim L = {0, d, 0}; Res r = think(p, L); tn += r.nodes; printf("%-70s score %5d depth %d nodes %lld\n", f, r.score, r.depth, r.nodes); }
    double dt = px_now() - t0; printf("total %lld nodes %.0f ms %.2f Mnps\n", tn, dt, tn / dt / 1000.0);
  }
  else if (cmd == "gen" && argc >= 6) { if (argc > 6) { if (!loadNetFile(argv[6])) { fprintf(stderr, "net load failed\n"); return 1; } } genData(atoi(argv[2]), atoi(argv[3]), strtoull(argv[4], 0, 10), argv[5]); }
  else if (cmd == "evalfen" && argc >= 3) { if (argc > 3 && !loadNetFile(argv[3])) { fprintf(stderr, "net load failed\n"); return 1; } int a[100]; fenToIO(argv[2], a); Pos p; setPos(p, a); printf("%d\n", evalPos(p)); }
  else if (cmd == "abi" && argc >= 3) {   // stdin: ints = io array (+ for "make": f t pr first). Used by tools/match.js for local tests without wasm.
    std::string sub = argv[2]; if (argc > 3) loadNetFile(argv[3]); int x, k = 0, mk[3] = {0, 0, 0}; memset(IO, 0, sizeof IO);
    if (sub == "make") for (int i = 0; i < 3 && scanf("%d", &x) == 1; i++) mk[i] = x;
    while (scanf("%d", &x) == 1 && k < 8192) IO[k++] = x;
    if (sub == "search") { px_search(); for (int i = 0; i < 7; i++) printf("%d ", IO[i]); puts(""); }
    else if (sub == "make") { int ok = px_makemove(mk[0], mk[1], mk[2]); printf("%d", ok); for (int i = 0; i < 69; i++) printf(" %d", IO[i]); puts(""); }
    else if (sub == "status") printf("%d\n", px_status());
    else if (sub == "eval") printf("%d\n", px_eval());
  }
  return 0;
}
#endif
