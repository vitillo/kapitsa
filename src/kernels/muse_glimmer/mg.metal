// Muse Glimmer (model_type "muse_glimmer" / "muse_glimmer_text"): kernels beyond the base library's dense
// matvec / verify8 / prefill GEMM / sampling kernels:
//  - mg_rms_norm_inplace: scaleless post-embedding RMSNorm (eps = 1e-5);
//  - mg_post_norm_add[_half]: post-sublayer RMSNorm (eps = 1e-8) + residual add, optionally fusing the next
//    sublayer's pre-norm into half for prefill GEMMs;
//  - mg_logit_post: output_multiplier and final_logit_softcapping in place;
//  - mg_prep: scaleless per-head QK RMSNorm, optional NeoX-halves RoPE (skipped on full-attention NoPE layers),
//    and K/V write into a sliding-window ring, full-attention linear cache, or prefill chunk buffer (with NI_KV_I8);
//  - mg_attn_d2[_t16] / mg_attn_d2_merge: single-dispatch GQA 16:1 decode attention (head_dim = 128, no sinks)
//    with fused sigmoid output gate;
//  - mg_attn_partial[_k16|_rows|_rows_k16|_tree|_tree_k16] + mg_attn_reduce_gate: split-K verify / KFlash tree
//    attention for GQA 16:1 with fused sigmoid output gate;
//  - mg_attn_prefill[_k16]: Metal 3 prefill attention for GQA 16:1 with fused sigmoid output gate;
//  - mg_kv_store / mg_kv_tree_compact: prefill chunk writeback and accepted-path tree compaction (fp16 and NI_KV_I8).

#ifndef NI_UNROLL
#define NI_UNROLL _Pragma("clang loop unroll(full)")
#endif

#if __METAL_VERSION__ >= 320
#define MG_FENCES 1
#else
#define MG_FENCES 0
#endif

#if MG_FENCES
NI_INLINE bool mg_arrive(device atomic_uint* cnt, uint n, uint tid, threadgroup uint& last) {
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    last = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed) == n - 1 ? 1u : 0u;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  return last != 0;
}
#endif

// Overflow-safe sigmoid under Metal fast-math (avoids 1/(1+inf) NaN for large negative inputs).
NI_INLINE float mg_sigmoid(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + metal::precise::exp(-x));
  const float ex = metal::precise::exp(x);
  return ex / (1.0f + ex);
}

NI_INLINE float4 mg_sigmoid4(float4 x) {
  return float4(mg_sigmoid(x.x), mg_sigmoid(x.y), mg_sigmoid(x.z), mg_sigmoid(x.w));
}

constant constexpr uint kMgD = 128;   // head_dim
constant constexpr uint kMgG = 16;    // GQA group ratio (32 Q heads / 2 KV heads)
#ifdef NI_KV_I8
constant constexpr uint kMgKvRow = (kMgD + 16) / 16 * 16;  // [128 int8][float scale][pad]: 144 bytes
#else
constant constexpr uint kMgKvRow = kMgD * 2;               // 128 halves: 256 bytes
#endif

NI_INLINE uint4 mg_kv_load8(const device char* base, size_t rowo, uint c8) {
#ifdef NI_KV_I8
  const float sc = *(const device float*)(base + rowo + kMgD);
  const uint2 q = *(const device uint2*)(base + rowo + c8 * 8);
  const char4 a = as_type<char4>(q.x), b = as_type<char4>(q.y);
  const half4 lo = half4(half(a.x) * sc, half(a.y) * sc, half(a.z) * sc, half(a.w) * sc);
  const half4 hi = half4(half(b.x) * sc, half(b.y) * sc, half(b.z) * sc, half(b.w) * sc);
  return uint4(as_type<uint2>(lo).x, as_type<uint2>(lo).y, as_type<uint2>(hi).x, as_type<uint2>(hi).y);
#else
  return *(const device uint4*)(base + rowo + c8 * 16);
#endif
}

NI_INLINE half4 mg_kv_load4(const device char* base, size_t rowo, uint c4) {
#ifdef NI_KV_I8
  const float sc = *(const device float*)(base + rowo + kMgD);
  const char4 a = *(const device char4*)(base + rowo + c4 * 4);
  return half4(half(a.x) * sc, half(a.y) * sc, half(a.z) * sc, half(a.w) * sc);
#else
  return *(const device half4*)(base + rowo + c4 * 8);
#endif
}

// ---- scaleless post-embedding RMSNorm ----
struct MgNormP {
  uint D;
  float eps;
};

// grid: R threadgroups x 256 threads
[[kernel]] void mg_rms_norm_inplace(device float* x [[buffer(0)]], constant MgNormP& p [[buffer(1)]],
                                    uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                    uint ntg [[threads_per_threadgroup]]) {
  threadgroup float red[32];
  device float4* xr = (device float4*)(x + size_t(r) * p.D);
  const uint n4 = p.D / 4;
  float ss = 0.0f;
  for (uint i = tid; i < n4; i += ntg) {
    const float4 v = xr[i];
    ss += dot(v, v);
  }
  ss = tg_sum(ss, red, tid, ntg);
  const float inv = metal::precise::rsqrt(ss / float(p.D) + p.eps);
  for (uint i = tid; i < n4; i += ntg) xr[i] *= inv;
}

// ---- post-sublayer RMSNorm + residual add (+ optional next pre-norm to half for prefill) ----
struct MgPostNormP {
  uint D;
  float eps_post;
  float eps_pre;
};

template <bool WRITE_HALF>
NI_INLINE void mg_post_norm_add_impl(device float* h, const device float* y, const device bfloat* post_w,
                                     const device bfloat* next_w, device half* xh, constant MgPostNormP& p,
                                     threadgroup float* red, uint r, uint tid, uint ntg) {
  device float4* hr = (device float4*)(h + size_t(r) * p.D);
  const device float4* yr = (const device float4*)(y + size_t(r) * p.D);
  const uint n4 = p.D / 4;
  float ssy = 0.0f;
  for (uint i = tid; i < n4; i += ntg) {
    const float4 v = yr[i];
    ssy += dot(v, v);
  }
  ssy = tg_sum(ssy, red, tid, ntg);
  const float inv_y = metal::precise::rsqrt(ssy / float(p.D) + p.eps_post);
  float ssh = 0.0f;
  for (uint i = tid; i < n4; i += ntg) {
    const uint k = i * 4;
    const float4 pw = float4(float(post_w[k]), float(post_w[k + 1]), float(post_w[k + 2]), float(post_w[k + 3]));
    const float4 hn = hr[i] + yr[i] * inv_y * pw;
    hr[i] = hn;
    if (WRITE_HALF) ssh += dot(hn, hn);
  }
  if (!WRITE_HALF) return;
  ssh = tg_sum(ssh, red, tid, ntg);
  const float inv_h = metal::precise::rsqrt(ssh / float(p.D) + p.eps_pre);
  device half4* xhr = (device half4*)(xh + size_t(r) * p.D);
  for (uint i = tid; i < n4; i += ntg) {
    const uint k = i * 4;
    const float4 nw = float4(float(next_w[k]), float(next_w[k + 1]), float(next_w[k + 2]), float(next_w[k + 3]));
    xhr[i] = half4(hr[i] * inv_h * nw);
  }
}

[[kernel]] void mg_post_norm_add(device float* h [[buffer(0)]], const device float* y [[buffer(1)]],
                                 const device bfloat* post_w [[buffer(2)]], const device bfloat* next_w [[buffer(3)]],
                                 device half* xh [[buffer(4)]], constant MgPostNormP& p [[buffer(5)]],
                                 uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                 uint ntg [[threads_per_threadgroup]]) {
  threadgroup float red[32];
  mg_post_norm_add_impl<false>(h, y, post_w, next_w, xh, p, red, r, tid, ntg);
}

[[kernel]] void mg_post_norm_add_half(device float* h [[buffer(0)]], const device float* y [[buffer(1)]],
                                      const device bfloat* post_w [[buffer(2)]],
                                      const device bfloat* next_w [[buffer(3)]], device half* xh [[buffer(4)]],
                                      constant MgPostNormP& p [[buffer(5)]], uint r [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]], uint ntg [[threads_per_threadgroup]]) {
  threadgroup float red[32];
  mg_post_norm_add_impl<true>(h, y, post_w, next_w, xh, p, red, r, tid, ntg);
}

// ---- logit output_multiplier + final_logit_softcapping in place ----
struct MgLogitPostP {
  uint n;        // total floats (R * vocab)
  float mult;    // output_multiplier
  float cap;     // final_logit_softcapping (<= 0 disables softcap)
  float inv_cap; // 1.0 / cap
};

[[kernel]] void mg_logit_post(device float* logits [[buffer(0)]], constant MgLogitPostP& p [[buffer(1)]],
                              uint gid [[thread_position_in_grid]]) {
  const uint idx = gid * 4;
  if (idx + 4 <= p.n) {
    float4 v = *(device float4*)(logits + idx) * p.mult;
    if (p.cap > 0.0f) v = p.cap * metal::precise::tanh(clamp(v * p.inv_cap, float4(-20.0f), float4(20.0f)));
    *(device float4*)(logits + idx) = v;
  } else {
    for (uint i = idx; i < p.n; ++i) {
      float v = logits[i] * p.mult;
      if (p.cap > 0.0f) v = p.cap * metal::precise::tanh(clamp(v * p.inv_cap, -20.0f, 20.0f));
      logits[i] = v;
    }
  }
}

// ---- Q/K scaleless RMSNorm + optional NeoX RoPE + K/V store (verify, tree verify, prefill) ----
struct MgPrepP {
  uint R, pos0, Hq, Hkv;
  uint rows, ring, rope, chunk, tree;
  float eps;
};

struct MgStoreP {
  uint T, t0, pos0, Hkv, rows, ring;
};

// Warp-only (1 simdgroup = 32 threads x float4 = 128 dims): zero threadgroup memory, zero barriers.
// grid: (Hq + 2 * Hkv, R) x 32 threads
[[kernel]] void mg_prep(const device float* q_in [[buffer(0)]], const device float* k_in [[buffer(1)]],
                        const device float* v_in [[buffer(2)]], device float* q_out [[buffer(3)]],
                        const device float* inv [[buffer(4)]], device char* kc [[buffer(5)]],
                        device char* vc [[buffer(6)]], constant MgPrepP& p [[buffer(7)]],
                        const device int* tree [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tg.x, t = tg.y;
  if (h >= p.Hq + p.Hkv) {  // value head
    const uint vh = h - p.Hq - p.Hkv;
    const float4 v = ((const device float4*)(v_in + (size_t(t) * p.Hkv + vh) * kMgD))[lane];
    if (p.chunk) {
      ((device half4*)vc)[(size_t(vh) * p.R + t) * (kMgD / 4) + lane] = half4(v);
    } else {
      const uint pos = p.pos0 + t;
      const size_t rowo = (size_t(vh) * p.rows + (p.ring ? pos % p.rows : pos)) * kMgKvRow;
#ifdef NI_KV_I8
      const float mx = simd_max(max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
      const float sc = mx > 0.0f ? mx / 127.0f : 1.0f;
      const float4 qv = rint(v / sc);
      ((device char4*)(vc + rowo))[lane] = char4(char(qv.x), char(qv.y), char(qv.z), char(qv.w));
      if (lane == 0) *(device float*)(vc + rowo + kMgD) = sc;
#else
      ((device half4*)(vc + rowo))[lane] = half4(v);
#endif
    }
    return;
  }
  const bool is_q = h < p.Hq;
  const uint kh = is_q ? h : (h - p.Hq);
  float4 v = is_q ? ((const device float4*)(q_in + (size_t(t) * p.Hq + kh) * kMgD))[lane]
                  : ((const device float4*)(k_in + (size_t(t) * p.Hkv + kh) * kMgD))[lane];
  const float ss = simd_sum(dot(v, v));
  v *= metal::precise::rsqrt(ss / float(kMgD) + p.eps);  // scaleless Q/K RMSNorm
  if (p.rope) {
    const float4 o = simd_shuffle_xor(v, 16);
    const float pos = float(p.pos0 + (p.tree ? uint(tree[kKfDep + t]) : t));
    float4 r;
    NI_UNROLL for (uint e = 0; e < 4; ++e) {
      const uint d = lane * 4 + e;
      const float ang = pos * inv[d % (kMgD / 2)];
      const float cs = metal::precise::cos(ang), sn = metal::precise::sin(ang);
      r[e] = d < kMgD / 2 ? v[e] * cs - o[e] * sn : v[e] * cs + o[e] * sn;
    }
    v = r;
  }
  if (is_q) {
    ((device float4*)(q_out + (size_t(t) * p.Hq + kh) * kMgD))[lane] = v;
  } else if (p.chunk) {
    ((device half4*)kc)[(size_t(kh) * p.R + t) * (kMgD / 4) + lane] = half4(v);
  } else {
    const uint pos = p.pos0 + t;
    const size_t rowo = (size_t(kh) * p.rows + (p.ring ? pos % p.rows : pos)) * kMgKvRow;
#ifdef NI_KV_I8
    const float mx = simd_max(max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w))));
    const float sc = mx > 0.0f ? mx / 127.0f : 1.0f;
    const float4 qv = rint(v / sc);
    ((device char4*)(kc + rowo))[lane] = char4(char(qv.x), char(qv.y), char(qv.z), char(qv.w));
    if (lane == 0) *(device float*)(kc + rowo + kMgD) = sc;
#else
    ((device half4*)(kc + rowo))[lane] = half4(v);
#endif
  }
}

// Prefill chunk K/V (half [Hkv][T][128]) -> cache (ring or linear, fp16 or NI_KV_I8).
// grid: (T - t0, 2 * Hkv) x 128 threads
[[kernel]] void mg_kv_store(const device half* ck [[buffer(0)]], const device half* cv [[buffer(1)]],
                            device char* kc [[buffer(2)]], device char* vc [[buffer(3)]],
                            constant MgStoreP& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                            uint d [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[32];
  const uint t = p.t0 + tg.x;
  const bool is_v = tg.y >= p.Hkv;
  const uint h = is_v ? (tg.y - p.Hkv) : tg.y;
  const uint pos = p.pos0 + t;
  const size_t rowo = (size_t(h) * p.rows + (p.ring ? pos % p.rows : pos)) * kMgKvRow;
  const half xh = (is_v ? cv : ck)[(size_t(h) * p.T + t) * kMgD + d];
  device char* dst = is_v ? vc : kc;
#ifdef NI_KV_I8
  const float x = float(xh);
  const float mx = tg_max(fabs(x), scratch, d, kMgD);
  const float sc = mx > 0.0f ? mx / 127.0f : 1.0f;
  dst[rowo + d] = (char)rint(x / sc);
  if (d == 0) *(device float*)(dst + rowo + kMgD) = sc;
#else
  (void)scratch;
  *(device half*)(dst + rowo + d * 2) = xh;
#endif
}

// KFlash tree compaction: move accepted path K/V rows pos0 + path[i] -> pos0 + i.
// grid: 2 * Hkv threadgroups x 128 threads
[[kernel]] void mg_kv_tree_compact(device char* kc [[buffer(0)]], device char* vc [[buffer(1)]],
                                   const device int* tree [[buffer(2)]], constant MgStoreP& p [[buffer(3)]],
                                   uint tg [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  const uint hh = tg % p.Hkv;
  device char* c = (tg >= p.Hkv ? vc : kc) + size_t(hh) * p.rows * kMgKvRow;
  const uint a = uint(tree[kKfA]);
  for (uint i = 1; i <= a; ++i) {
    const uint src = uint(tree[kKfPath + i]);
    if (src == i) continue;
    const uint ps = p.pos0 + src, pd = p.pos0 + i;
    const size_t srco = size_t(p.ring ? ps % p.rows : ps) * kMgKvRow;
    const size_t dsto = size_t(p.ring ? pd % p.rows : pd) * kMgKvRow;
#ifdef NI_KV_I8
    c[dsto + d] = c[srco + d];
    if (d == 0) *(device float*)(c + dsto + kMgD) = *(const device float*)(c + srco + kMgD);
#else
    *(device half*)(c + dsto + d * 2) = *(const device half*)(c + srco + d * 2);
#endif
  }
}

// ---- single-dispatch fused decode attention (G = 16, head_dim = 128, no sinks, fused sigmoid gate) ----
struct MgAttnD2P {
  uint pos, Hq, Hkv;
  uint rows, ring, rope;
  uint k0;    // first visible key
  uint tps;   // tiles per split
  uint S;     // splits
  float eps, scale;
  uint split; // 1: write partials only; mg_attn_d2_merge merges splits
};

template <uint TK>
NI_INLINE void mg_d2_load(const device char* kb, const device char* vb, uint t0, uint ke, uint own, uint rows,
                          uint ring, uint tid, thread uint4* kr, thread uint4* vr) {
  NI_UNROLL for (uint j = 0; j < TK / 8; ++j) {
    const uint key = t0 + tid / 16 + 8 * j;
    kr[j] = uint4(0);
    vr[j] = uint4(0);
    if (key < ke && key != own) {
      const size_t rowo = size_t(ring ? key % rows : key) * kMgKvRow;
      const uint c8 = tid % 16;
      kr[j] = mg_kv_load8(kb, rowo, c8);
      vr[j] = mg_kv_load8(vb, rowo, c8);
    }
  }
}

// Scaleless RMSNorm + optional NeoX-halves RoPE across 32 lanes (4 consecutive dims per lane).
NI_INLINE float4 mg_d2_norm_rope(float4 v, uint lane, float eps, uint rope, constant float2* cs) {
  const float ss = simd_sum(dot(v, v));
  v *= metal::precise::rsqrt(ss / float(kMgD) + eps);
  if (rope) {
    const float4 o = simd_shuffle_xor(v, 16);
    float4 r;
    NI_UNROLL for (uint e = 0; e < 4; ++e) {
      const uint d = lane * 4 + e;
      const float2 c = cs[d % (kMgD / 2)];
      r[e] = d < kMgD / 2 ? v[e] * c.x - o[e] * c.y : v[e] * c.x + o[e] * c.y;
    }
    v = r;
  }
  return v;
}

NI_INLINE void mg_attn_d2_merge_impl(const device float* part_o, const device float* part_ml, const device float* gate,
                                     device float* out, uint S, uint kvh, uint tid) {
  const uint h = tid / 16, dd = (tid % 16) * 8;
  NI_UNROLL for (uint gh = 0; gh < 2; ++gh) {
    const uint hq = kvh * kMgG + gh * 8 + h;
    const device float* ml = part_ml + size_t(hq) * S * 2;
    const device float4* po = (const device float4*)(part_o + size_t(hq) * S * kMgD + dd);
    float Mx = -1e30f;
    for (uint t = 0; t < S; ++t) Mx = max(Mx, ml[t * 2]);
    float den = 0.0f;
    float4 n0 = 0.0f, n1 = 0.0f;
    _Pragma("clang loop unroll_count(4)") for (uint t = 0; t < S; ++t) {
      const float mc = ml[t * 2];
      if (mc <= -1e29f) continue;
      const float wt = exp2(mc - Mx);
      den += wt * ml[t * 2 + 1];
      n0 += wt * po[t * (kMgD / 4)];
      n1 += wt * po[t * (kMgD / 4) + 1];
    }
    const float inv = den > 0.0f ? 1.0f / den : 0.0f;
    const float4 g0 = ((const device float4*)(gate + hq * kMgD + dd))[0];
    const float4 g1 = ((const device float4*)(gate + hq * kMgD + dd))[1];
    ((device float4*)(out + hq * kMgD + dd))[0] = n0 * inv * mg_sigmoid4(g0);
    ((device float4*)(out + hq * kMgD + dd))[1] = n1 * inv * mg_sigmoid4(g1);
  }
}

NI_INLINE void mg_d2_store_q(threadgroup float* qs, uint h, uint lane, float4 v) {
  ((threadgroup float4*)(qs + h * kMgD))[lane] = v;
}
NI_INLINE void mg_d2_store_q(threadgroup half* qs, uint h, uint lane, float4 v) {
  ((threadgroup half4*)(qs + h * kMgD))[lane] = half4(v);
}
NI_INLINE void mg_d2_load_q(const threadgroup float* qs, uint d, thread simdgroup_float8x8& qf0,
                            thread simdgroup_float8x8& qf1) {
  simdgroup_load(qf0, qs + d * 8, kMgD);
  simdgroup_load(qf1, qs + 8 * kMgD + d * 8, kMgD);
}
NI_INLINE void mg_d2_load_q(const threadgroup half* qs, uint d, thread simdgroup_float8x8& qf0,
                            thread simdgroup_float8x8& qf1) {
  simdgroup_half8x8 qh0, qh1;
  simdgroup_load(qh0, qs + d * 8, kMgD);
  simdgroup_load(qh1, qs + 8 * kMgD + d * 8, kMgD);
  qf0.thread_elements()[0] = float(qh0.thread_elements()[0]);
  qf0.thread_elements()[1] = float(qh0.thread_elements()[1]);
  qf1.thread_elements()[0] = float(qh1.thread_elements()[0]);
  qf1.thread_elements()[1] = float(qh1.thread_elements()[1]);
}

template <uint TK, typename QT>
NI_INLINE void mg_attn_d2_impl(const device float* q_in, const device float* k_in, const device float* v_in,
                               const device float* gate, constant float2* cs, device char* kc, device char* vc,
                               device float* out, device float* part_o, device float* part_ml, device atomic_uint* cnt,
                               constant MgAttnD2P& p, uint2 tg, uint tid, uint sg, uint lane, threadgroup uint4* kvt,
                               threadgroup QT* qs, threadgroup float* xml, threadgroup uint& last) {
  constexpr uint NK = TK / 8;
  const uint split = tg.x, kvh = tg.y;
  const float l2e = M_LOG2E_F;
  const uint ks = p.k0 + split * p.tps * TK, ke = min(ks + p.tps * TK, p.pos + 1);
  const uint ntiles = ke > ks ? (ke - ks + TK - 1) / TK : 0u;
  const bool own = p.pos >= ks && p.pos < ke;
  device char* kbh = kc + size_t(kvh) * p.rows * kMgKvRow;
  device char* vbh = vc + size_t(kvh) * p.rows * kMgKvRow;
  const device char* kb = kbh;
  const device char* vb = vbh;
  uint4 kr[NK], vr[NK];
  if (ntiles > 0) mg_d2_load<TK>(kb, vb, ks, ke, p.pos, p.rows, p.ring, tid, kr, vr);
  // 16 query heads of this KV head: 4 heads per simdgroup (4 simdgroups = 128 threads)
  NI_UNROLL for (uint j = 0; j < 4; ++j) {
    const uint h = sg * 4 + j;
    float4 v = ((const device float4*)(q_in + (kvh * kMgG + h) * kMgD))[lane];
    v = mg_d2_norm_rope(v, lane, p.eps, p.rope, cs) * (p.scale * l2e);
    mg_d2_store_q(qs, h, lane, v);
  }
  // Own position's K/V written to cache (and into the matching tile below) by the split holding p.pos.
  half4 own_kv = half4(0.0h);
  if (own && sg < 2) {
    const uint slot = p.ring ? p.pos % p.rows : p.pos;
    device char* cbase = (sg == 0 ? kbh : vbh) + size_t(slot) * kMgKvRow;
    if (sg == 0) {
      const float4 v = ((const device float4*)(k_in + kvh * kMgD))[lane];
      own_kv = half4(mg_d2_norm_rope(v, lane, p.eps, p.rope, cs));
    } else {
      own_kv = half4(((const device float4*)(v_in + kvh * kMgD))[lane]);
    }
#ifdef NI_KV_I8
    float mx = max(max(fabs(float(own_kv.x)), fabs(float(own_kv.y))),
                   max(fabs(float(own_kv.z)), fabs(float(own_kv.w))));
    mx = simd_max(mx);
    const float sc = mx > 0.0f ? mx / 127.0f : 1.0f;
    char4 q;
    q.x = (char)rint(float(own_kv.x) / sc);
    q.y = (char)rint(float(own_kv.y) / sc);
    q.z = (char)rint(float(own_kv.z) / sc);
    q.w = (char)rint(float(own_kv.w) / sc);
    *(device char4*)(cbase + lane * 4) = q;
    if (lane == 0) *(device float*)(cbase + kMgD) = sc;
    own_kv = half4(half(q.x) * sc, half(q.y) * sc, half(q.z) * sc, half(q.w) * sc);
#else
    *(device half4*)(cbase + lane * 8) = own_kv;
#endif
  }
  simdgroup_float8x8 o[2][kMgD / 8];
  NI_UNROLL for (uint gh = 0; gh < 2; ++gh)
    NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d) o[gh][d] = simdgroup_float8x8(0);
  const uint qq = lane / 4;
  const uint cc = (qq & 2) * 2 + (lane % 2) * 2;
  const uint row = (qq & 4) + (lane / 2) % 4;
  float m[2] = {-1e30f, -1e30f}, l[2] = {0.0f, 0.0f};
  const threadgroup half* kth = (const threadgroup half*)kvt + sg * 8 * kMgD;
  const threadgroup half* vth = (const threadgroup half*)kvt + TK * kMgD + sg * 8 * kMgD;
  for (uint t = 0; t < ntiles; ++t) {
    const uint t0 = ks + t * TK;
    NI_UNROLL for (uint j = 0; j < NK; ++j) {
      if (t0 + tid / 16 + 8 * j == p.pos) continue;
      kvt[(tid / 16 + 8 * j) * (kMgD / 8) + tid % 16] = kr[j];
      kvt[TK * kMgD / 8 + (tid / 16 + 8 * j) * (kMgD / 8) + tid % 16] = vr[j];
    }
    if (own && sg < 2 && p.pos >= t0 && p.pos < t0 + TK)
      ((threadgroup half4*)kvt)[(sg * TK + p.pos - t0) * (kMgD / 4) + lane] = own_kv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t + 1 < ntiles) mg_d2_load<TK>(kb, vb, t0 + TK, ke, p.pos, p.rows, p.ring, tid, kr, vr);
    if (sg < NK) {
      simdgroup_float8x8 s0[2], s1[2];
      s0[0] = simdgroup_float8x8(0); s0[1] = simdgroup_float8x8(0);
      s1[0] = simdgroup_float8x8(0); s1[1] = simdgroup_float8x8(0);
      NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d) {
        simdgroup_half8x8 kh;
        simdgroup_float8x8 kf;
        simdgroup_load(kh, kth + d * 8, kMgD, ulong2(0, 0), true);
        kf.thread_elements()[0] = float(kh.thread_elements()[0]);
        kf.thread_elements()[1] = float(kh.thread_elements()[1]);
        simdgroup_float8x8 qf0, qf1;
        mg_d2_load_q(qs, d, qf0, qf1);
        simdgroup_multiply_accumulate(s0[d & 1], qf0, kf, s0[d & 1]);
        simdgroup_multiply_accumulate(s1[d & 1], qf1, kf, s1[d & 1]);
      }
      simdgroup_float8x8 pf[2];
      float corr[2];
      NI_UNROLL for (uint gh = 0; gh < 2; ++gh) {
        float sv[2], tmax = -1e30f;
        NI_UNROLL for (uint e = 0; e < 2; ++e) {
          const uint key = t0 + sg * 8 + cc + e;
          sv[e] = gh == 0 ? (s0[0].thread_elements()[e] + s0[1].thread_elements()[e])
                          : (s1[0].thread_elements()[e] + s1[1].thread_elements()[e]);
          if (key >= ke) sv[e] = -1e30f;
          tmax = max(tmax, sv[e]);
        }
        tmax = max(tmax, simd_shuffle_xor(tmax, 1));
        tmax = max(tmax, simd_shuffle_xor(tmax, 8));
        const float mn = max(m[gh], tmax);
        corr[gh] = m[gh] <= -1e29f ? 0.0f : exp2(m[gh] - mn);
        float psum = 0.0f;
        NI_UNROLL for (uint e = 0; e < 2; ++e) {
          const float pv = sv[e] <= -1e29f ? 0.0f : exp2(sv[e] - mn);
          psum += pv;
          pf[gh].thread_elements()[e] = pv;
        }
        psum += simd_shuffle_xor(psum, 1);
        psum += simd_shuffle_xor(psum, 8);
        l[gh] = l[gh] * corr[gh] + psum;
        m[gh] = mn;
      }
      NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d) {
        simdgroup_half8x8 vh;
        simdgroup_float8x8 vf;
        simdgroup_load(vh, vth + d * 8, kMgD);
        vf.thread_elements()[0] = float(vh.thread_elements()[0]);
        vf.thread_elements()[1] = float(vh.thread_elements()[1]);
        NI_UNROLL for (uint gh = 0; gh < 2; ++gh) {
          o[gh][d].thread_elements()[0] *= corr[gh];
          o[gh][d].thread_elements()[1] *= corr[gh];
          simdgroup_multiply_accumulate(o[gh][d], pf[gh], vf, o[gh][d]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Intra-threadgroup merge across NK simdgroups: write all 16 heads' (m, l), then merge 8 heads at a time in kvt.
  if (cc == 0 && sg < NK) {
    NI_UNROLL for (uint gh = 0; gh < 2; ++gh) {
      xml[(sg * kMgG + gh * 8 + row) * 2 + 0] = m[gh];
      xml[(sg * kMgG + gh * 8 + row) * 2 + 1] = l[gh];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* xo = (threadgroup float*)kvt;  // exact fit for [NK][8][128] floats
  const uint h = tid / 16, dd = (tid % 16) * 8;
  NI_UNROLL for (uint gh = 0; gh < 2; ++gh) {
    if (gh > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < NK) {
      float M = -1e30f;
      NI_UNROLL for (uint j = 0; j < NK; ++j) M = max(M, xml[(j * kMgG + gh * 8 + row) * 2]);
      const float w = m[gh] <= -1e29f ? 0.0f : exp2(m[gh] - M);
      NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d)
        NI_UNROLL for (uint e = 0; e < 2; ++e)
            xo[(sg * 8 + row) * kMgD + d * 8 + cc + e] = o[gh][d].thread_elements()[e] * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint hq = kvh * kMgG + gh * 8 + h;
    float Mh = -1e30f, Lh = 0.0f;
    NI_UNROLL for (uint j = 0; j < NK; ++j) Mh = max(Mh, xml[(j * kMgG + gh * 8 + h) * 2]);
    NI_UNROLL for (uint j = 0; j < NK; ++j) {
      const float mj = xml[(j * kMgG + gh * 8 + h) * 2];
      if (mj > -1e29f) Lh += xml[(j * kMgG + gh * 8 + h) * 2 + 1] * exp2(mj - Mh);
    }
    float4 o0 = 0.0f, o1 = 0.0f;
    NI_UNROLL for (uint j = 0; j < NK; ++j) {
      o0 += ((const threadgroup float4*)(xo + (j * 8 + h) * kMgD + dd))[0];
      o1 += ((const threadgroup float4*)(xo + (j * 8 + h) * kMgD + dd))[1];
    }
    if (p.S == 1) {
      const float inv = Lh > 0.0f ? 1.0f / Lh : 0.0f;
      const float4 g0 = ((const device float4*)(gate + hq * kMgD + dd))[0];
      const float4 g1 = ((const device float4*)(gate + hq * kMgD + dd))[1];
      ((device float4*)(out + hq * kMgD + dd))[0] = o0 * inv * mg_sigmoid4(g0);
      ((device float4*)(out + hq * kMgD + dd))[1] = o1 * inv * mg_sigmoid4(g1);
    } else {
      const size_t pb = size_t(hq) * p.S + split;
      ((device float4*)(part_o + pb * kMgD + dd))[0] = o0;
      ((device float4*)(part_o + pb * kMgD + dd))[1] = o1;
      if (tid % 16 == 0) {
        part_ml[pb * 2 + 0] = Mh;
        part_ml[pb * 2 + 1] = Lh;
      }
    }
  }
  if (p.S == 1 || !MG_FENCES || p.split) return;
#if MG_FENCES
  if (!mg_arrive(cnt + kvh, p.S, tid, last)) return;
  mg_attn_d2_merge_impl(part_o, part_ml, gate, out, p.S, kvh, tid);
  if (tid == 0) atomic_store_explicit(cnt + kvh, 0u, memory_order_relaxed);
#endif
}

[[kernel, max_total_threads_per_threadgroup(128)]] void mg_attn_d2_merge(
    const device float* gate [[buffer(3)]], device float* out [[buffer(7)]], const device float* part_o [[buffer(8)]],
    const device float* part_ml [[buffer(9)]], constant MgAttnD2P& p [[buffer(11)]],
    uint kvh [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  mg_attn_d2_merge_impl(part_o, part_ml, gate, out, p.S, kvh, tid);
}

// mg_attn_d2 (TK=32, fp32 qs): 25,092 B static tg mem.
// mg_attn_d2_t16 (TK=16, half qs): 12,548 B static tg mem (<= 16,384 B for MTL_SHADER_VALIDATION=1).
#define MG_ATTN_D2(NAME, TK, QT)                                                                                       \
  [[kernel, max_total_threads_per_threadgroup(128)]] void NAME(                                                        \
      const device float* q_in [[buffer(0)]], const device float* k_in [[buffer(1)]],                                  \
      const device float* v_in [[buffer(2)]], const device float* gate [[buffer(3)]],                                  \
      constant float2* cs [[buffer(4)]], device char* kc [[buffer(5)]], device char* vc [[buffer(6)]],                 \
      device float* out [[buffer(7)]], device float* part_o [[buffer(8)]], device float* part_ml [[buffer(9)]],        \
      device atomic_uint* cnt [[buffer(10)]], constant MgAttnD2P& p [[buffer(11)]],                                    \
      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                             \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                           \
    threadgroup uint4 kvt[2 * TK * kMgD / 8];                                                                          \
    threadgroup QT qs[kMgG * kMgD];                                                                                    \
    threadgroup float xml[(TK / 8) * kMgG * 2];                                                                        \
    threadgroup uint last;                                                                                             \
    mg_attn_d2_impl<TK, QT>(q_in, k_in, v_in, gate, cs, kc, vc, out, part_o, part_ml, cnt, p, tg, tid, sg, lane, kvt,  \
                            qs, xml, last);                                                                            \
  }
MG_ATTN_D2(mg_attn_d2, 32, float)
MG_ATTN_D2(mg_attn_d2_t16, 16, half)

// ---- split-K verify / KFlash tree attention (G = 16, head_dim = 128, no sinks, fused gate in reduce) ----
struct MgAttnP {
  uint R, pos0, Hq, Hkv;
  uint rows, ring, window, k0;
  uint chunk, nchunks;
  float scale;
};

template <uint KT, bool TREE>
NI_INLINE void mg_attn_partial_impl(const device float* q, const device char* kc, const device char* vc,
                                    device float* part_o, device float* part_ml, constant MgAttnP& p,
                                    const device int* tree, uint3 tg, uint tid, uint sg, uint lane, uint ntg,
                                    threadgroup half4* kt, threadgroup half4* vt) {
  const uint chunk = tg.x, kvh = tg.y, r = tg.z;
  const uint G = p.Hq / p.Hkv, hq = kvh * G + sg;
  const uint qpos = p.pos0 + (TREE ? uint(tree[kKfDep + r]) : r);
  const uint mrow = TREE ? uint(tree[kKfMask + r]) : 0u;
  const uint lo = p.window && qpos + 1 > p.window ? qpos + 1 - p.window : 0u;
  const uint start = p.k0 + chunk * p.chunk, end = min(start + p.chunk, p.pos0 + r + 1);
  const float4 qv = ((const device float4*)(q + (size_t(r) * p.Hq + hq) * kMgD))[lane] * p.scale;
  float4 acc = 0.0f;
  float m = -INFINITY, l = 0.0f;
  const device char* kb = kc + size_t(kvh) * p.rows * kMgKvRow;
  const device char* vb = vc + size_t(kvh) * p.rows * kMgKvRow;
  for (uint t0 = start; t0 < end; t0 += KT) {
    const uint n = min(KT, end - t0);
    for (uint i = tid; i < n * kMgD / 4; i += ntg) {
      const uint key = t0 + i / (kMgD / 4);
      const size_t rowo = size_t(p.ring ? key % p.rows : key) * kMgKvRow;
      const uint c4 = i % (kMgD / 4);
      kt[i] = mg_kv_load4(kb, rowo, c4);
      vt[i] = mg_kv_load4(vb, rowo, c4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < n; ++j) {
      if (t0 + j < lo) continue;
      if (TREE && t0 + j >= p.pos0 && !((mrow >> (t0 + j - p.pos0)) & 1u)) continue;
      const float s = simd_sum(dot(qv, float4(kt[j * kMgD / 4 + lane])));
      const float mn = max(m, s);
      const float corr = m == -INFINITY ? 0.0f : metal::fast::exp(m - mn);
      const float e = metal::fast::exp(s - mn);
      l = l * corr + e;
      acc = acc * corr + e * float4(vt[j * kMgD / 4 + lane]);
      m = mn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const size_t base = (size_t(r) * p.Hq + hq) * p.nchunks + chunk;
  ((device float4*)(part_o + base * kMgD))[lane] = acc;
  if (lane == 0) {
    part_ml[base * 2 + 0] = m;
    part_ml[base * 2 + 1] = l;
  }
}

#define MG_ATTN_PARTIAL(NAME, KT, TREE)                                                                                \
  [[kernel]] void NAME(const device float* q [[buffer(0)]], const device char* kc [[buffer(1)]],                       \
                       const device char* vc [[buffer(2)]], device float* part_o [[buffer(3)]],                        \
                       device float* part_ml [[buffer(4)]], constant MgAttnP& p [[buffer(5)]],                         \
                       const device int* tree [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],                \
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],           \
                       uint lane [[thread_index_in_simdgroup]], uint3 ntg3 [[threads_per_threadgroup]]) {              \
    threadgroup half4 kt[KT * kMgD / 4];                                                                               \
    threadgroup half4 vt[KT * kMgD / 4];                                                                               \
    mg_attn_partial_impl<KT, TREE>(q, kc, vc, part_o, part_ml, p, tree, tg, tid, sg, lane, ntg3.x, kt, vt);            \
  }
MG_ATTN_PARTIAL(mg_attn_partial, 32, false)
MG_ATTN_PARTIAL(mg_attn_partial_k16, 16, false)
MG_ATTN_PARTIAL(mg_attn_partial_tree, 32, true)
MG_ATTN_PARTIAL(mg_attn_partial_tree_k16, 16, true)

// Multi-row split-K verify attention (R <= 8, non-tree): hardware 8x8 simdgroup MMA over R query rows x BK keys.
// Splits the 16 query heads across 2 threadgroups of 8 simdgroups (256 threads) to avoid register spills on M1.
// grid: (nchunks, Hkv * 2, 1) x 256 threads
template <uint BK>
NI_INLINE void mg_attn_partial_rows_impl(const device float* q, const device char* kc, const device char* vc,
                                         device float* part_o, device float* part_ml, constant MgAttnP& p, uint2 tg,
                                         uint tid, uint sg, uint lane, uint ntg, threadgroup half* kt,
                                         threadgroup half* vt) {
  constexpr uint kLD = kMgD + 8;
  const uint chunk = tg.x, kvh = tg.y >> 1, h_half = tg.y & 1u;
  const uint G = p.Hq / p.Hkv, hq = kvh * G + h_half * 8u + sg;
  const uint R = min(p.R, 8u);
  const float qscale = p.scale * M_LOG2E_F;
  const uint qq = lane / 4;
  const uint rr = (qq & 4) + (lane / 2) % 4, cc = (qq & 2) * 2 + (lane % 2) * 2;
  simdgroup_half8x8 qf[kMgD / 8];
  {
    const device float* qr = q + (size_t(min(rr, R - 1)) * p.Hq + hq) * kMgD + cc;
    NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d) {
      const float2 v = *(const device float2*)(qr + d * 8) * qscale;
      qf[d].thread_elements()[0] = half(v.x);
      qf[d].thread_elements()[1] = half(v.y);
    }
  }
  simdgroup_float8x8 o[kMgD / 8];
  NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d) o[d] = simdgroup_float8x8(0);
  float m = -1e30f, l = 0.0f;
  const uint qpos = p.pos0 + rr;
  const uint lo = p.window && qpos + 1 > p.window ? qpos + 1 - p.window : 0u;
  const uint start = p.k0 + chunk * p.chunk, end = min(start + p.chunk, p.pos0 + R);
  const device char* kb = kc + size_t(kvh) * p.rows * kMgKvRow;
  const device char* vb = vc + size_t(kvh) * p.rows * kMgKvRow;
  for (uint t0 = start; t0 < end; t0 += BK) {
    for (uint i = tid; i < BK * kMgD / 8; i += ntg) {
      const uint rk = i / (kMgD / 8), c = (i % (kMgD / 8)) * 8, key = t0 + rk;
      uint4 kv4 = uint4(0), vv4 = uint4(0);
      if (key < end) {
        const size_t rowo = size_t(p.ring ? key % p.rows : key) * kMgKvRow;
        kv4 = mg_kv_load8(kb, rowo, c / 8);
        vv4 = mg_kv_load8(vb, rowo, c / 8);
      }
      *(threadgroup uint4*)(kt + rk * kLD + c) = kv4;
      *(threadgroup uint4*)(vt + rk * kLD + c) = vv4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 sf[BK / 8];
    NI_UNROLL for (uint j = 0; j < BK / 8; ++j) {
      sf[j] = simdgroup_float8x8(0);
      NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d) {
        simdgroup_half8x8 kf;
        simdgroup_load(kf, kt + (j * 8) * kLD + d * 8, kLD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(sf[j], qf[d], kf, sf[j]);
      }
    }
    float tmax = -1e30f;
    NI_UNROLL for (uint j = 0; j < BK / 8; ++j)
      NI_UNROLL for (uint e = 0; e < 2; ++e) {
        float v = sf[j].thread_elements()[e];
        const uint key = t0 + j * 8 + cc + e;
        if (key > qpos || key < lo || key >= end) v = -1e30f;
        sf[j].thread_elements()[e] = v;
        tmax = max(tmax, v);
      }
    tmax = max(tmax, simd_shuffle_xor(tmax, 1));
    tmax = max(tmax, simd_shuffle_xor(tmax, 8));
    const float mn = max(m, tmax);
    const float corr = m <= -1e29f ? 0.0f : exp2(m - mn);
    float psum = 0.0f;
    simdgroup_half8x8 pf[BK / 8];
    NI_UNROLL for (uint j = 0; j < BK / 8; ++j)
      NI_UNROLL for (uint e = 0; e < 2; ++e) {
        const float v = sf[j].thread_elements()[e];
        const float pv = v <= -1e29f ? 0.0f : exp2(v - mn);
        psum += pv;
        pf[j].thread_elements()[e] = half(pv);
      }
    psum += simd_shuffle_xor(psum, 1);
    psum += simd_shuffle_xor(psum, 8);
    l = l * corr + psum;
    m = mn;
    NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d) {
      o[d].thread_elements()[0] *= corr;
      o[d].thread_elements()[1] *= corr;
      NI_UNROLL for (uint j = 0; j < BK / 8; ++j) {
        simdgroup_half8x8 vf;
        simdgroup_load(vf, vt + (j * 8) * kLD + d * 8, kLD);
        simdgroup_multiply_accumulate(o[d], pf[j], vf, o[d]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (rr < R) {
    const size_t base = (size_t(rr) * p.Hq + hq) * p.nchunks + chunk;
    device float* op = part_o + base * kMgD + cc;
    NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d)
      *(device float2*)(op + d * 8) = float2(o[d].thread_elements()[0], o[d].thread_elements()[1]);
    if (cc == 0) {
      part_ml[base * 2 + 0] = m <= -1e29f ? -INFINITY : m * M_LN2_F;
      part_ml[base * 2 + 1] = l;
    }
  }
}

#define MG_ATTN_PARTIAL_ROWS(NAME, BK)                                                                                 \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                        \
      const device float* q [[buffer(0)]], const device char* kc [[buffer(1)]], const device char* vc [[buffer(2)]],   \
      device float* part_o [[buffer(3)]], device float* part_ml [[buffer(4)]], constant MgAttnP& p [[buffer(5)]],      \
      uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                             \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                             \
      uint3 ntg3 [[threads_per_threadgroup]]) {                                                                        \
    threadgroup half kt[BK * (kMgD + 8)];                                                                              \
    threadgroup half vt[BK * (kMgD + 8)];                                                                              \
    mg_attn_partial_rows_impl<BK>(q, kc, vc, part_o, part_ml, p, tg.xy, tid, sg, lane, ntg3.x, kt, vt);                \
  }
MG_ATTN_PARTIAL_ROWS(mg_attn_partial_rows, 32)
MG_ATTN_PARTIAL_ROWS(mg_attn_partial_rows_k16, 16)

// Combine split-K partials (no sinks) and apply fused sigmoid output gate -> out fp32 [R][Hq * 128].
// grid: (Hq, R) x 128 threads
[[kernel]] void mg_attn_reduce_gate(const device float* part_o [[buffer(0)]], const device float* part_ml [[buffer(1)]],
                                    const device float* gate [[buffer(2)]], device float* out [[buffer(3)]],
                                    constant MgAttnP& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                    uint d [[thread_index_in_threadgroup]]) {
  const uint h = tg.x, r = tg.y;
  const size_t base = (size_t(r) * p.Hq + h) * p.nchunks;
  float M = -INFINITY;
  for (uint c = 0; c < p.nchunks; ++c) M = max(M, part_ml[(base + c) * 2]);
  float num = 0.0f, den = 0.0f;
  for (uint c = 0; c < p.nchunks; ++c) {
    const float mc = part_ml[(base + c) * 2];
    if (mc == -INFINITY) continue;
    const float w = metal::precise::exp(mc - M);
    num += w * part_o[(base + c) * kMgD + d];
    den += w * part_ml[(base + c) * 2 + 1];
  }
  const size_t idx = (size_t(r) * p.Hq + h) * kMgD + d;
  out[idx] = (den > 0.0f ? num / den : 0.0f) * mg_sigmoid(gate[idx]);
}

// ---- Metal 3 prefill attention (G = 16, head_dim = 128, no sinks, fused sigmoid gate -> half out) ----
struct MgAttnPfP {
  uint T, pos0, Hq, Hkv;
  uint rows, ring, window;
  float scale;
};
constant constexpr uint kMgPfLD = kMgD + 8;

// grid: (ceil(T / 8), Hkv * 2) x 256 threads (8 simdgroups = 8 query heads per TG; avoids 512-thread spill on M1)
template <uint BK>
NI_INLINE void mg_attn_prefill_impl(const device float* q, const device char* kc, const device char* vc,
                                    const device half* ck, const device half* cv, const device float* gate,
                                    device half* out, constant MgAttnPfP& p, uint2 tg, uint tid, uint sg, uint lane,
                                    uint ntg, threadgroup half* kt, threadgroup half* vt) {
  const uint G = p.Hq / p.Hkv, kvh = tg.y >> 1, h = kvh * G + (tg.y & 1u) * 8u + sg;
  const uint t0 = tg.x * 8;
  const float qscale = p.scale * M_LOG2E_F;
  const uint qq = lane / 4;
  const uint rr = (qq & 4) + (lane / 2) % 4, cc = (qq & 2) * 2 + (lane % 2) * 2;
  const uint my_t = t0 + rr;
  simdgroup_half8x8 qf[kMgD / 8];
  {
    const device float* qr = q + (size_t(min(my_t, p.T - 1)) * p.Hq + h) * kMgD + cc;
    NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d) {
      const float2 v = *(const device float2*)(qr + d * 8) * qscale;
      qf[d].thread_elements()[0] = half(v.x);
      qf[d].thread_elements()[1] = half(v.y);
    }
  }
  simdgroup_float8x8 o[kMgD / 8];
  NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d) o[d] = simdgroup_float8x8(0);
  float m = -1e30f, l = 0.0f;
  const uint qpos = p.pos0 + my_t;
  const uint lo = p.window && qpos + 1 > p.window ? qpos + 1 - p.window : 0u;
  const uint kend = p.pos0 + min(t0 + 8, p.T);
  const uint kfirst = p.window && p.pos0 + t0 + 1 > p.window ? p.pos0 + t0 + 1 - p.window : 0u;
  const device char* kb = kc + size_t(kvh) * p.rows * kMgKvRow;
  const device char* vb = vc + size_t(kvh) * p.rows * kMgKvRow;
  const device half* ckb = ck + size_t(kvh) * p.T * kMgD;
  const device half* cvb = cv + size_t(kvh) * p.T * kMgD;
  for (uint k0 = kfirst / BK * BK; k0 < kend; k0 += BK) {
    for (uint i = tid; i < BK * kMgD / 8; i += ntg) {
      const uint r = i / (kMgD / 8), c = (i % (kMgD / 8)) * 8, key = k0 + r;
      uint4 kv4 = uint4(0), vv4 = uint4(0);
      if (key >= kfirst && key < kend) {
        if (key >= p.pos0) {
          const size_t at = size_t(key - p.pos0) * kMgD + c;
          kv4 = *(const device uint4*)(ckb + at);
          vv4 = *(const device uint4*)(cvb + at);
        } else {
          const size_t rowo = size_t(p.ring ? key % p.rows : key) * kMgKvRow;
          kv4 = mg_kv_load8(kb, rowo, c / 8);
          vv4 = mg_kv_load8(vb, rowo, c / 8);
        }
      }
      *(threadgroup uint4*)(kt + r * kMgPfLD + c) = kv4;
      *(threadgroup uint4*)(vt + r * kMgPfLD + c) = vv4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 sf[BK / 8];
    NI_UNROLL for (uint j = 0; j < BK / 8; ++j) {
      sf[j] = simdgroup_float8x8(0);
      NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d) {
        simdgroup_half8x8 kf;
        simdgroup_load(kf, kt + (j * 8) * kMgPfLD + d * 8, kMgPfLD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(sf[j], qf[d], kf, sf[j]);
      }
    }
    float tmax = -1e30f;
    NI_UNROLL for (uint j = 0; j < BK / 8; ++j)
      NI_UNROLL for (uint e = 0; e < 2; ++e) {
        float v = sf[j].thread_elements()[e];
        const uint key = k0 + j * 8 + cc + e;
        if (key > qpos || key < lo || key >= kend) v = -1e30f;
        sf[j].thread_elements()[e] = v;
        tmax = max(tmax, v);
      }
    tmax = max(tmax, simd_shuffle_xor(tmax, 1));
    tmax = max(tmax, simd_shuffle_xor(tmax, 8));
    const float mn = max(m, tmax);
    const float corr = m <= -1e29f ? 0.0f : exp2(m - mn);
    float psum = 0.0f;
    simdgroup_half8x8 pf[BK / 8];
    NI_UNROLL for (uint j = 0; j < BK / 8; ++j)
      NI_UNROLL for (uint e = 0; e < 2; ++e) {
        const float v = sf[j].thread_elements()[e];
        const float pv = v <= -1e29f ? 0.0f : exp2(v - mn);
        psum += pv;
        pf[j].thread_elements()[e] = half(pv);
      }
    psum += simd_shuffle_xor(psum, 1);
    psum += simd_shuffle_xor(psum, 8);
    l = l * corr + psum;
    m = mn;
    NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d) {
      o[d].thread_elements()[0] *= corr;
      o[d].thread_elements()[1] *= corr;
    }
    NI_UNROLL for (uint j = 0; j < BK / 8; ++j)
      NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d) {
        simdgroup_half8x8 vf;
        simdgroup_load(vf, vt + (j * 8) * kMgPfLD + d * 8, kMgPfLD);
        simdgroup_multiply_accumulate(o[d], pf[j], vf, o[d]);
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (my_t < p.T) {
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    const size_t row_off = (size_t(my_t) * p.Hq + h) * kMgD + cc;
    const device float* gr = gate + row_off;
    device half* dst = out + row_off;
    NI_UNROLL for (uint d = 0; d < kMgD / 8; ++d) {
      const float2 gv = *(const device float2*)(gr + d * 8);
      const float2 ov = float2(o[d].thread_elements()[0], o[d].thread_elements()[1]) * inv;
      *(device half2*)(dst + d * 8) = half2(half(ov.x * mg_sigmoid(gv.x)), half(ov.y * mg_sigmoid(gv.y)));
    }
  }
}

// BK=32: 17,408 B static tg mem; _k16 (BK=16): 8,704 B (<= 16,384 B for MTL_SHADER_VALIDATION=1, 3 TGs/core on M1).
#define MG_ATTN_PREFILL(NAME, BK)                                                                                      \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                                        \
      const device float* q [[buffer(0)]], const device char* kc [[buffer(1)]], const device char* vc [[buffer(2)]],   \
      const device half* ck [[buffer(3)]], const device half* cv [[buffer(4)]],                                        \
      const device float* gate [[buffer(5)]], device half* out [[buffer(6)]], constant MgAttnPfP& p [[buffer(7)]],     \
      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                             \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                             \
      uint2 ntg2 [[threads_per_threadgroup]]) {                                                                        \
    threadgroup half kt[BK * kMgPfLD];                                                                                 \
    threadgroup half vt[BK * kMgPfLD];                                                                                 \
    mg_attn_prefill_impl<BK>(q, kc, vc, ck, cv, gate, out, p, tg, tid, sg, lane, ntg2.x, kt, vt);                      \
  }
MG_ATTN_PREFILL(mg_attn_prefill, 32)
MG_ATTN_PREFILL(mg_attn_prefill_k16, 16)
