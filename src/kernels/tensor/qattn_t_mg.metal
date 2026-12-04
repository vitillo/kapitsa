#include "common.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// ---- Muse Glimmer prefill and verify attention on the GPU's matrix units (Metal 4 tensor_ops; Apple10 = M5) ----
// Head dim D = 128, GQA ratio G = 16 (32 query heads / 2 KV heads). Each 16x16 register tile packs 1 token x all 16
// query heads of one KV head (row r = kvh * 16 + r), so every row in a simdgroup shares the exact same causal limit
// and sliding-window lower bound. Uses nhf_mma (nh_attn_t.metal) and qa_load_kv (qattn_t.metal), both of which sort
// before this file in embed_kernels_tensor.cmake. Supports fp16 and NI_KV_I8 KV caches.

constant constexpr uint kMgTD = 128;
constant constexpr uint kMgTG = 16;
constant constexpr uint kMgTKfDep = 33;   // kflash.h's kKfDep
constant constexpr uint kMgTKfMask = 65;  // kflash.h's kKfMask

#ifdef NI_KV_I8
constant constexpr uint kMgTKvRow = (kMgTD + 16) / 16 * 16;  // 144 bytes
#else
constant constexpr uint kMgTKvRow = kMgTD * 2;               // 256 bytes
#endif

NI_INLINE float mg_t_sig(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + metal::precise::exp(-x));
  const float ex = metal::precise::exp(x);
  return ex / (1.0f + ex);
}

NI_INLINE float4 mg_t_sig4(float4 x) {
  return float4(mg_t_sig(x.x), mg_t_sig(x.y), mg_t_sig(x.z), mg_t_sig(x.w));
}

NI_INLINE uint4 mg_t_kv_load8(const device char* base, size_t rowo, uint c8) {
#ifdef NI_KV_I8
  const float sc = *(const device float*)(base + rowo + kMgTD);
  const uint2 q = *(const device uint2*)(base + rowo + c8 * 8);
  const char4 a = as_type<char4>(q.x), b = as_type<char4>(q.y);
  const half4 lo = half4(half(a.x) * sc, half(a.y) * sc, half(a.z) * sc, half(a.w) * sc);
  const half4 hi = half4(half(b.x) * sc, half(b.y) * sc, half(b.z) * sc, half(b.w) * sc);
  return uint4(as_type<uint2>(lo).x, as_type<uint2>(lo).y, as_type<uint2>(hi).x, as_type<uint2>(hi).y);
#else
  return *(const device uint4*)(base + rowo + c8 * 16);
#endif
}

struct MgAttnTP {  // = MgAttnPfP
  uint T, pos0, Hq, Hkv;
  uint rows, ring, window;
  float scale;
};

// Prefill attention: NS tokens per threadgroup x all 16 query heads of KV head kvh, fused sigmoid gate -> half out.
// grid: (ceil(T / NS), Hkv) x (32 * NS) threads; heaviest (latest) blocks scheduled first.
template <int NS, int BK, int LD>
NI_INLINE void qattn_mg_impl(const device float* q, const device char* kc, const device char* vc, const device half* ck,
                             const device half* cv, const device float* gate, device half* out, constant MgAttnTP& p,
                             uint2 tg, uint sg, ushort lane, threadgroup half* kt, threadgroup half* vt) {
  constexpr int D = 128, KT = BK / 16;
  const uint ntg = (p.T + NS - 1) / NS;
  const uint kvh = tg.y, tgt0 = (ntg - 1 - tg.x) * NS, t0 = tgt0 + sg;
  const bool live = t0 < p.T;
  const uint tid = sg * 32 + lane;
  const short qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), fn = ((qid & 2) | (lane & 1)) * 4;
  const uint hd[2] = {kvh * kMgTG + uint(fm), kvh * kMgTG + uint(fm + 8)};
  const uint tk = min(t0, p.T - 1);
  const uint lim = p.pos0 + tk;
  const uint lo = p.window && lim + 1 > p.window ? lim + 1 - p.window : 0u;
  const uint kend = p.pos0 + min(tgt0 + uint(NS), p.T);
  const uint kfirst = p.window && p.pos0 + tgt0 + 1 > p.window ? p.pos0 + tgt0 + 1 - p.window : 0u;
  const float qscale = p.scale * M_LOG2E_F;
  nhf_h8 qf[D / 16];
  _Pragma("clang loop unroll(full)") for (short id = 0; id < D / 16; ++id)
      _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
    const float4 x = *(const device float4*)(q + (size_t(tk) * p.Hq + hd[i]) * D + id * 16 + fn) * qscale;
    qf[id][4 * i + 0] = half(x.x);
    qf[id][4 * i + 1] = half(x.y);
    qf[id][4 * i + 2] = half(x.z);
    qf[id][4 * i + 3] = half(x.w);
  }
  nhf_f8 o[D / 16];
  _Pragma("clang loop unroll(full)") for (short id = 0; id < D / 16; ++id) o[id] = nhf_f8(0.0f);
  float m[2] = {-1e30f, -1e30f}, l[2] = {0.0f, 0.0f};
  const device char* kb = kc + size_t(kvh) * p.rows * kMgTKvRow;
  const device char* vb = vc + size_t(kvh) * p.rows * kMgTKvRow;
  const device half* ckb = ck + size_t(kvh) * p.T * D;
  const device half* cvb = cv + size_t(kvh) * p.T * D;
  for (uint k0 = kfirst / BK * BK; k0 < kend; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < BK * (D / 8); i += 32 * NS) {
      const uint r = i / (D / 8), c = (i % (D / 8)) * 8, key = k0 + r;
      uint4 kv4 = uint4(0), vv4 = uint4(0);
      if (key >= kfirst && key < kend) {
        if (key >= p.pos0) {
          const size_t at = size_t(key - p.pos0) * D + c;
          kv4 = *(const device uint4*)(ckb + at);
          vv4 = *(const device uint4*)(cvb + at);
        } else {
          const size_t rowo = size_t(p.ring ? key % p.rows : key) * kMgTKvRow;
          kv4 = mg_t_kv_load8(kb, rowo, c / 8);
          vv4 = mg_t_kv_load8(vb, rowo, c / 8);
        }
      }
      *(threadgroup uint4*)(kt + r * LD + c) = kv4;
      *(threadgroup uint4*)(vt + r * LD + c) = vv4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live || k0 > lim || k0 + BK <= lo) continue;
    nhf_f8 sf[KT > 1 ? KT : 2];
    _Pragma("clang loop unroll(full)") for (short f = 0; f < (KT > 1 ? KT : 2); ++f) sf[f] = nhf_f8(0.0f);
    _Pragma("clang loop unroll(full)") for (short f = 0; f < KT; f += 2)
        _Pragma("clang loop unroll(full)") for (short id = 0; id < D / 16; ++id) {
      const nhf_h8 ka = qa_load_kv<LD>(kt, 16 * f, id * 16, fm, fn);
      const nhf_h8 kb2 = KT > 1 ? qa_load_kv<LD>(kt, 16 * f + 16, id * 16, fm, fn) : ka;
      nhf_mma<half, half, true>(sf[f], sf[f + 1], qf[id], ka, kb2);
    }
    const bool edge = k0 + BK - 1 > lim || k0 < lo;
    float corr[2];
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
      float mx = -1e30f;
      _Pragma("clang loop unroll(full)") for (short f = 0; f < KT; ++f)
          _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
        float v = sf[f][4 * i + j];
        const uint key = k0 + 16 * f + fn + j;
        if (edge && (key > lim || key < lo)) v = -1e30f;
        sf[f][4 * i + j] = v;
        mx = max(mx, v);
      }
      mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
      mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
      const float mn = max(m[i], mx);
      corr[i] = m[i] <= -1e29f ? 0.0f : exp2(m[i] - mn);
      m[i] = mn;
      float ps = 0.0f;
      _Pragma("clang loop unroll(full)") for (short f = 0; f < KT; ++f)
          _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
        const float v = sf[f][4 * i + j];
        const float pv = v <= -1e29f ? 0.0f : exp2(v - mn);
        sf[f][4 * i + j] = pv;
        ps += pv;
      }
      ps += simd_shuffle_xor(ps, ushort(1));
      ps += simd_shuffle_xor(ps, ushort(8));
      l[i] = l[i] * corr[i] + ps;
    }
    if (!simd_all(corr[0] == 1.0f && corr[1] == 1.0f)) {
      _Pragma("clang loop unroll(full)") for (short id = 0; id < D / 16; ++id)
          _Pragma("clang loop unroll(full)") for (short e = 0; e < 8; ++e) o[id][e] *= corr[e >> 2];
    }
    _Pragma("clang loop unroll(full)") for (short f = 0; f < KT; ++f) {
      const nhf_h8 pf = nhf_h8(sf[f]);
      _Pragma("clang loop unroll(full)") for (short id = 0; id < D / 16; id += 2) {
        const nhf_h8 v0 = qa_load_kv<LD>(vt, 16 * f, id * 16, fm, fn);
        const nhf_h8 v1 = qa_load_kv<LD>(vt, 16 * f, id * 16 + 16, fm, fn);
        nhf_mma<half, half, false>(o[id], o[id + 1], pf, v0, v1);
      }
    }
  }
  if (!live) return;
  _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
    const float inv = l[i] > 0.0f ? 1.0f / l[i] : 0.0f;
    const size_t row_off = (size_t(t0) * p.Hq + hd[i]) * D;
    const device float* gr = gate + row_off;
    device half* dst = out + row_off;
    _Pragma("clang loop unroll(full)") for (short id = 0; id < D / 16; ++id) {
      const float4 g4 = *(const device float4*)(gr + id * 16 + fn);
      const float4 r = float4(o[id][4 * i], o[id][4 * i + 1], o[id][4 * i + 2], o[id][4 * i + 3]) * inv * mg_t_sig4(g4);
      *(device half4*)(dst + id * 16 + fn) = half4(r);
    }
  }
}

#define QATTN_MG(NAME, NS, BK, LD)                                                                                     \
  [[kernel, max_total_threads_per_threadgroup(32 * NS)]] void NAME(                                                    \
      const device float* q [[buffer(0)]], const device char* kc [[buffer(1)]], const device char* vc [[buffer(2)]],   \
      const device half* ck [[buffer(3)]], const device half* cv [[buffer(4)]],                                        \
      const device float* gate [[buffer(5)]], device half* out [[buffer(6)]], constant MgAttnTP& p [[buffer(7)]],      \
      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],                           \
      uint lane [[thread_index_in_simdgroup]]) {                                                                       \
    threadgroup half kt[BK * LD], vt[BK * LD];                                                                         \
    qattn_mg_impl<NS, BK, LD>(q, kc, vc, ck, cv, gate, out, p, tg, sg, ushort(lane), kt, vt);                          \
  }
QATTN_MG(qattn_mg_s8k32p, 8, 32, 136)
QATTN_MG(qattn_mg_s4k16, 4, 16, 128)

// ---- Multi-row verify & KFlash tree verify attention on M5 matrix units (G = 16, head_dim = 128) ----
// 8 verify rows per threadgroup (1 simdgroup per row x all 16 query heads of KV head kvh), 32-key tiles (16,384 B).
// grid: (nchunks, Hkv, (R + 7) / 8) x 256 threads. Writes part_o / part_ml in mg_attn_reduce_gate's layout.
struct MgAttnVP {  // = MgAttnP
  uint R, pos0, Hq, Hkv;
  uint rows, ring, window, k0;
  uint chunk, nchunks;
  float scale;
};

template <int BK, int LD, bool TREE>
NI_INLINE void mg_attn_t_verify_impl(const device float* q, const device char* kc, const device char* vc,
                                     device float* part_o, device float* part_ml, constant MgAttnVP& p,
                                     const device int* tree, uint3 tg, uint sg, ushort lane, threadgroup half* kt,
                                     threadgroup half* vt) {
  constexpr int D = 128, KT = BK / 16, NS = 8;
  const uint c = tg.x, kvh = tg.y, r_base = tg.z * NS, r = r_base + sg;
  const uint tid = sg * 32 + lane;
  const bool live = r < p.R;
  const uint r_clamped = min(r, p.R - 1);
  const uint cs = p.k0 + c * p.chunk;
  const uint ce = min(cs + p.chunk, p.pos0 + min(r_base + NS, p.R));
  const short qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), fn = ((qid & 2) | (lane & 1)) * 4;
  const uint hd[2] = {kvh * kMgTG + uint(fm), kvh * kMgTG + uint(fm + 8)};
  const uint qpos = p.pos0 + (TREE ? uint(tree[kMgTKfDep + r_clamped]) : r_clamped);
  const uint anc = TREE ? uint(tree[kMgTKfMask + r_clamped]) : 0u;
  const uint lim = p.pos0 + r_clamped;
  const uint lo = p.window && qpos + 1 > p.window ? qpos + 1 - p.window : 0u;
  const float qscale = p.scale * M_LOG2E_F;
  nhf_h8 qf[D / 16];
  _Pragma("clang loop unroll(full)") for (short id = 0; id < D / 16; ++id)
      _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
    const float4 x = *(const device float4*)(q + (size_t(r_clamped) * p.Hq + hd[i]) * D + id * 16 + fn) * qscale;
    qf[id][4 * i + 0] = half(x.x);
    qf[id][4 * i + 1] = half(x.y);
    qf[id][4 * i + 2] = half(x.z);
    qf[id][4 * i + 3] = half(x.w);
  }
  nhf_f8 o[D / 16];
  _Pragma("clang loop unroll(full)") for (short id = 0; id < D / 16; ++id) o[id] = nhf_f8(0.0f);
  float m[2] = {-1e30f, -1e30f}, l[2] = {0.0f, 0.0f};
  const device char* kb = kc + size_t(kvh) * p.rows * kMgTKvRow;
  const device char* vb = vc + size_t(kvh) * p.rows * kMgTKvRow;
  for (uint k0 = cs; k0 < ce; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < BK * (D / 8); i += 32 * NS) {
      const uint rr = i / (D / 8), cc = (i % (D / 8)) * 8, key = k0 + rr;
      uint4 kv4 = uint4(0), vv4 = uint4(0);
      if (key < ce) {
        const size_t rowo = size_t(p.ring ? key % p.rows : key) * kMgTKvRow;
        kv4 = mg_t_kv_load8(kb, rowo, cc / 8);
        vv4 = mg_t_kv_load8(vb, rowo, cc / 8);
      }
      *(threadgroup uint4*)(kt + rr * LD + cc) = kv4;
      *(threadgroup uint4*)(vt + rr * LD + cc) = vv4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!live || k0 > lim || k0 + BK <= lo) continue;
    nhf_f8 sf[KT];
    _Pragma("clang loop unroll(full)") for (short f = 0; f < KT; ++f) sf[f] = nhf_f8(0.0f);
    _Pragma("clang loop unroll(full)") for (short f = 0; f < KT; f += 2)
        _Pragma("clang loop unroll(full)") for (short id = 0; id < D / 16; ++id) {
      const nhf_h8 ka = qa_load_kv<LD>(kt, 16 * f, id * 16, fm, fn);
      const nhf_h8 kb2 = qa_load_kv<LD>(kt, 16 * f + 16, id * 16, fm, fn);
      nhf_mma<half, half, true>(sf[f], sf[f + 1], qf[id], ka, kb2);
    }
    const bool edge = (TREE && k0 + BK > p.pos0) || k0 + BK > ce || k0 + BK - 1 > lim || k0 < lo;
    float corr[2];
    _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
      float mx = -1e30f;
      _Pragma("clang loop unroll(full)") for (short f = 0; f < KT; ++f)
          _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
        float v = sf[f][4 * i + j];
        const uint key = k0 + 16 * f + fn + j;
        bool mask = key >= ce || key > lim || key < lo;
        if (TREE && !mask && key >= p.pos0 && !((anc >> (key - p.pos0)) & 1u)) mask = true;
        if (edge && mask) v = -1e30f;
        sf[f][4 * i + j] = v;
        mx = max(mx, v);
      }
      mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
      mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
      const float mn = max(m[i], mx);
      corr[i] = m[i] <= -1e29f ? 0.0f : exp2(m[i] - mn);
      m[i] = mn;
      float ps = 0.0f;
      _Pragma("clang loop unroll(full)") for (short f = 0; f < KT; ++f)
          _Pragma("clang loop unroll(full)") for (short j = 0; j < 4; ++j) {
        const float v = sf[f][4 * i + j];
        const float pv = v <= -1e29f ? 0.0f : exp2(v - mn);
        sf[f][4 * i + j] = pv;
        ps += pv;
      }
      ps += simd_shuffle_xor(ps, ushort(1));
      ps += simd_shuffle_xor(ps, ushort(8));
      l[i] = l[i] * corr[i] + ps;
    }
    if (!simd_all(corr[0] == 1.0f && corr[1] == 1.0f)) {
      _Pragma("clang loop unroll(full)") for (short id = 0; id < D / 16; ++id)
          _Pragma("clang loop unroll(full)") for (short e = 0; e < 8; ++e) o[id][e] *= corr[e >> 2];
    }
    _Pragma("clang loop unroll(full)") for (short f = 0; f < KT; ++f) {
      const nhf_h8 pf = nhf_h8(sf[f]);
      _Pragma("clang loop unroll(full)") for (short id = 0; id < D / 16; id += 2) {
        const nhf_h8 v0 = qa_load_kv<LD>(vt, 16 * f, id * 16, fm, fn);
        const nhf_h8 v1 = qa_load_kv<LD>(vt, 16 * f, id * 16 + 16, fm, fn);
        nhf_mma<half, half, false>(o[id], o[id + 1], pf, v0, v1);
      }
    }
  }
  if (!live) return;
  _Pragma("clang loop unroll(full)") for (short i = 0; i < 2; ++i) {
    const size_t base = (size_t(r) * p.Hq + hd[i]) * p.nchunks + c;
    _Pragma("clang loop unroll(full)") for (short id = 0; id < D / 16; ++id)
        *(device float4*)(part_o + base * D + id * 16 + fn) =
            float4(o[id][4 * i], o[id][4 * i + 1], o[id][4 * i + 2], o[id][4 * i + 3]);
    if (fn == 0) {
      part_ml[base * 2 + 0] = l[i] > 0.0f ? m[i] * 0.6931471805599453f : -INFINITY;
      part_ml[base * 2 + 1] = l[i];
    }
  }
}

#define MG_ATTN_T_VERIFY(NAME, TREE)                                                                                   \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                        \
      const device float* q [[buffer(0)]], const device char* kc [[buffer(1)]], const device char* vc [[buffer(2)]],   \
      device float* part_o [[buffer(3)]], device float* part_ml [[buffer(4)]], constant MgAttnVP& p [[buffer(5)]],     \
      const device int* tree [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                           \
    threadgroup half kt[32 * 128], vt[32 * 128];                                                                       \
    mg_attn_t_verify_impl<32, 128, TREE>(q, kc, vc, part_o, part_ml, p, tree, tg, sg, ushort(lane), kt, vt);           \
  }
MG_ATTN_T_VERIFY(mg_attn_t_rows, false)
MG_ATTN_T_VERIFY(mg_attn_t_tree, true)
