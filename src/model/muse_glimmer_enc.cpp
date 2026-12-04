// Muse Glimmer decode, prefill, KFlash verify/tree, sampling, and DFlashTarget GEMM encoders.
#include "model/muse_glimmer.h"

#include "engine/device_profile.h"
#include "model/kparams.h"
#include "model/qwen35.h"
#include "model/sampler.h"
#include "util/log.h"

#include <algorithm>
#include <cstring>

namespace ni {

namespace {

bool small_tiles() {
  static const bool v = getenv("MTL_SHADER_VALIDATION") || env_on("NI_MG_K16");
  return v;
}

uint32_t gpu_cores() {
  static const uint32_t c = uint32_t(std::max(1, Gpu::get().core_count()));
  return c;
}

V8Seg seg(const QLinear* L, const Buffer& y, uint32_t y_ld = 0, bool add = false) {
  return V8Seg{L, y, y_ld, add, {}};
}

struct V8Plan {
  int nf, cs, ks;
};

V8Plan mg_v8_plan(uint32_t N, uint32_t K, int nf_def) {
  static const uint32_t full = 64u * gpu_cores();
  V8Plan p{nf_def, 4, 1};
  const uint32_t blocks = (N + uint32_t(8 * p.nf) - 1) / uint32_t(8 * p.nf);
  const uint32_t gpr = K / 64;
  p.ks = gpr >= 16 ? 4 : gpr >= 8 ? 2 : 1;
  if (p.ks == 4 && gpr >= 32 && blocks * 4 < full) p.ks = 8;
  p.cs = 8;
  const int kplan = v8_knobs().kplan;
  if (kplan >= 1 && gpr >= 64) {
    p.ks = kplan >= 2 && gpr >= 256 ? 16 : 8;
    p.cs = 1;
  }
  p.cs = std::max(1, std::min(p.cs, (p.ks > 8 ? 16 : 8) / p.ks));
  return p;
}

struct V8tPlan {
  int nt, ks, pf;
};

V8tPlan mg_v8t_plan(uint32_t Ntot, uint32_t K) {
  const uint32_t gpr = K / 64;
  V8tPlan p{(Ntot + 15) / 16 > 8192 ? 32 : 16, gpr > 32 && gpr <= 64 ? 4 : 8, 0};
  p.pf = (p.nt == 32 || gpr > 32) ? 1 : 0;
  while (p.ks > 1 && gpr < uint32_t(p.ks)) p.ks /= 2;
  return p;
}

}  // namespace

// ---- primitive encoders ----

void MuseGlimmer::enc_embed(Encoder& e, const Buffer& tokens, int tok_off, int R, const Buffer& out) {
  const uint32_t D = uint32_t(cfg_.hidden);
  const kp::Embed ep{D, uint32_t(embed_.gs), uint32_t(tok_off)};
  e.use(pipe(embed_.q4() ? std::string("embed_q4") : "embed_" + embed_.fmt()));
  e.buf(0, embed_.w->buf); e.buf(1, embed_.s->buf); e.buf(2, embed_.b->buf);
  e.buf(3, tokens); e.buf(4, out);
  e.val(5, ep);
  e.dispatch((D / 8 + 63) / 64, uint32_t(R), 1, 64);
}

void MuseGlimmer::enc_rms_norm_inplace(Encoder& e, const Buffer& x, int R, float eps) {
  const kp::MgNorm p{uint32_t(cfg_.hidden), eps};
  e.use(pipe("mg_rms_norm_inplace"));
  e.buf(0, x);
  e.val(1, p);
  e.dispatch(uint32_t(R), 1, 1, 256);
}

void MuseGlimmer::enc_post_norm_add(Encoder& e, const Buffer& h, const Buffer& y, const Tensor* post_w, int R,
                                    const Tensor* next_w, const Buffer* xh) {
  const bool half = next_w && xh;
  const kp::MgPostNorm p{uint32_t(cfg_.hidden), cfg_.post_eps, cfg_.eps};
  e.use(pipe(half ? "mg_post_norm_add_half" : "mg_post_norm_add"));
  e.buf(0, h); e.buf(1, y); e.buf(2, post_w->buf);
  e.buf(3, half ? next_w->buf : post_w->buf);
  e.buf(4, half ? *xh : h);
  e.val(5, p);
  e.dispatch(uint32_t(R), 1, 1, 256);
}

void MuseGlimmer::enc_logit_post(Encoder& e, const Buffer& logits, int R) {
  if (cfg_.output_mult == 1.0f && cfg_.logit_cap <= 0.0f) return;
  const uint32_t n = uint32_t(size_t(R) * size_t(cfg_.vocab));
  const kp::MgLogitPost p{n, cfg_.output_mult, cfg_.logit_cap, cfg_.logit_cap > 0.0f ? 1.0f / cfg_.logit_cap : 0.0f};
  e.use(pipe("mg_logit_post"));
  e.buf(0, logits); e.val(1, p);
  e.dispatch(((n + 3) / 4 + 255) / 256, 1, 1, 256);
}

void MuseGlimmer::enc_capture(Encoder& e, int li, const Buffer& h, int pos0, int R) {
  if (!cap_ || li >= int(cap_->slot.size()) || cap_->slot[size_t(li)] < 0) return;
  const int lo = std::max(pos0, cap_->pos_base);
  const int hi = std::min(pos0 + R, cap_->pos_base + cap_->rows);
  if (lo >= hi) return;
  const uint32_t D = uint32_t(cfg_.hidden);
  const kp::DflCapture cp{D, cap_->ld, uint32_t(cap_->slot[size_t(li)]) * D, uint32_t(lo - cap_->pos_base)};
  e.use(pipe("dfl_capture"));
  e.buf(0, h, size_t(lo - pos0) * D * 4);
  e.buf(1, cap_->dst);
  e.val(2, cp);
  e.dispatch((D / 4 + 255) / 256, uint32_t(hi - lo), 1, 256);
}

// ---- decode (R = 1) matvec encoders ----

void MuseGlimmer::enc_mv(Encoder& e, const std::vector<V8Seg>& segs, const Buffer& x, const Tensor* norm) {
  if (segs.empty() || segs.size() > 4) fatal("MuseGlimmer: bad matvec seg count %zu", segs.size());
  for (size_t i = 1; i < segs.size(); ++i) {
    if (!segs[i].L->same_format(*segs[0].L)) {
      std::vector<V8Seg> same, rest;
      for (const auto& sg : segs) (sg.L->same_format(*segs[0].L) ? same : rest).push_back(sg);
      enc_mv(e, same, x, norm);
      enc_mv(e, rest, x, norm);
      return;
    }
  }
  const QLinear& f0 = *segs[0].L;
  const uint32_t K = f0.K;
  if (f0.q4() || f0.q8() || (f0.bits == 6 && f0.gs == 64)) {
    constexpr uint32_t rows = 4, nsg = 2, per_tg = rows * nsg;
    e.use(pipe("qmvf_b" + std::to_string(f0.bits) + "_t1_r4" + (norm ? "_norm" : "")));
    kp::Qmvf p{};
    p.K = K; p.R = 1; p.x_ld = K; p.nseg = uint32_t(segs.size()); p.eps = cfg_.eps;
    uint32_t tg = 0;
    for (size_t i = 0; i < 4; ++i) {
      const V8Seg& sg = segs[std::min(i, segs.size() - 1)];
      if (i < segs.size()) {
        p.N[i] = sg.L->N; p.y_ld[i] = sg.y_ld ? sg.y_ld : sg.L->N; p.add[i] = sg.add ? 1u : 0u;
        p.tg_begin[i] = tg;
        tg += (sg.L->N + per_tg - 1) / per_tg;
      }
      e.buf(int(i * 4 + 0), sg.L->w->buf); e.buf(int(i * 4 + 1), sg.L->s->buf);
      e.buf(int(i * 4 + 2), sg.L->b->buf); e.buf(int(i * 4 + 3), sg.y);
    }
    p.tg_begin[segs.size()] = tg;
    e.buf(16, x); e.val(17, p); e.buf(18, norm ? norm->buf : x); e.buf(19, x);
    e.dispatch(1, tg, 1, 32 * nsg);
    return;
  }
  constexpr uint32_t rows = 2, nsg = 8;
  if (segs.size() == 1 && segs[0].add) {
    const V8Seg& sg = segs[0];
    e.use(pipe("qmvg_" + f0.fmt() + "_r2_add" + (norm ? "_norm" : "")));
    const kp::Qmv p{sg.L->N, K, K, sg.L->N, cfg_.eps};
    e.buf(0, sg.L->w->buf); e.buf(1, sg.L->s->buf); e.buf(2, sg.L->b->buf);
    e.buf(3, x); e.buf(4, sg.y); e.val(5, p); e.buf(6, sg.y); e.buf(7, norm ? norm->buf : x);
    e.dispatch((sg.L->N + rows * nsg - 1) / (rows * nsg), 1, 1, 32 * nsg);
    return;
  }
  e.use(pipe("qmvg_multi_" + f0.fmt()));
  kp::QmvMulti2 p{};
  p.K = K; p.nseg = uint32_t(segs.size()); p.eps = cfg_.eps; p.norm = norm ? 1u : 0u;
  uint32_t tg = 0;
  for (size_t i = 0; i < 4; ++i) {
    const V8Seg& sg = segs[std::min(i, segs.size() - 1)];
    if (i < segs.size()) {
      p.N[i] = sg.L->N; p.bits[i] = uint32_t(sg.L->bits); p.tg_begin[i] = tg;
      tg += (sg.L->N + rows * nsg - 1) / (rows * nsg);
    }
    e.buf(int(i * 4 + 0), sg.L->w->buf); e.buf(int(i * 4 + 1), sg.L->s->buf);
    e.buf(int(i * 4 + 2), sg.L->b->buf); e.buf(int(i * 4 + 3), sg.y);
  }
  p.tg_begin[segs.size()] = tg;
  e.buf(16, x); e.val(17, p); e.buf(18, norm ? norm->buf : x); e.buf(19, x);
  e.dispatch(tg, 1, 1, 32 * nsg);
}

void MuseGlimmer::enc_mv_gu(Encoder& e, const QLinear& g, const QLinear& u, const Buffer& x, const Tensor* norm,
                            const Buffer& out) {
  if ((g.q4() || g.q8()) && g.same_format(u)) {
    constexpr uint32_t rows = 4, nsg = 2, per_tg = rows * nsg;
    e.use(pipe("qmvf_gu_b" + std::to_string(g.bits) + "_t1_r4" + (norm ? "_norm" : "")));
    kp::Qmvf p{};
    p.K = g.K; p.R = 1; p.x_ld = g.K; p.nseg = 2; p.eps = cfg_.eps;
    const uint32_t tg = (g.N + per_tg - 1) / per_tg;
    p.N[0] = g.N; p.N[1] = u.N; p.y_ld[0] = g.N; p.y_ld[1] = u.N;
    p.tg_begin[0] = 0; p.tg_begin[1] = tg; p.tg_begin[2] = tg;
    e.buf(0, g.w->buf); e.buf(1, g.s->buf); e.buf(2, g.b->buf); e.buf(3, out);
    e.buf(4, u.w->buf); e.buf(5, u.s->buf); e.buf(6, u.b->buf); e.buf(7, out);
    e.buf(8, g.w->buf); e.buf(9, g.s->buf); e.buf(10, g.b->buf); e.buf(11, out);
    e.buf(12, u.w->buf); e.buf(13, u.s->buf); e.buf(14, u.b->buf); e.buf(15, out);
    e.buf(16, x); e.val(17, p); e.buf(18, norm ? norm->buf : x); e.buf(19, x);
    e.dispatch(1, tg, 1, 32 * nsg);
    return;
  }
  enc_mv(e, {seg(&g, mh_), seg(&u, mu_)}, x, norm);
  const uint32_t n = g.N;
  e.use(pipe("swiglu_f32"));
  e.buf(0, mh_); e.buf(1, mu_); e.buf(2, out); e.val(3, n);
  e.dispatch((n + 255) / 256, 1, 1, 256);
}

void MuseGlimmer::enc_layer_decode(Encoder& e, Seq& s, int li, int pos, const Buffer* x_override) {
  const Buffer& xb = x_override ? *x_override : x_;
  const MuseGlimmerLayer& L = layers_[size_t(li)];
  const bool ring = L.kind == 'S';
  const uint32_t rows = uint32_t(cache_rows(s, li));
  const uint32_t win = ring ? uint32_t(cfg_.window) : 0u;
  const uint32_t k0 = win && uint32_t(pos) + 1 > win ? uint32_t(pos) + 1 - win : 0u;
  enc_mv(e, {seg(&L.q, q_), seg(&L.k, k_), seg(&L.v, v_), seg(&L.gate, gate_)}, xb, L.in_norm);
  const uint32_t tk = small_tiles() ? 16u : 32u;
  const uint32_t nkeys = uint32_t(pos) + 1 - k0;
  const uint32_t total_tiles = (nkeys + tk - 1) / tk;
  const uint32_t max_s = std::min<uint32_t>(64u, std::max<uint32_t>(1u, total_tiles));
  const uint32_t want = std::max<uint32_t>(1u, (gpu_cores() + uint32_t(cfg_.hkv) - 1) / uint32_t(cfg_.hkv));
  const uint32_t S = total_tiles <= 2 ? 1u : std::min(max_s, want);
  const uint32_t tps = (total_tiles + S - 1) / S;
  const kp::MgAttnD2 ap{uint32_t(pos), uint32_t(cfg_.hq), uint32_t(cfg_.hkv), rows, ring ? 1u : 0u,
                        L.rope_theta > 0.0 ? 1u : 0u, k0, tps, S, cfg_.eps, cfg_.qk_scale, split_merges_ ? 1u : 0u};
  e.use(pipe(small_tiles() ? "mg_attn_d2_t16" : "mg_attn_d2"));
  e.buf(0, q_); e.buf(1, k_); e.buf(2, v_); e.buf(3, gate_);
  e.bytes(4, rope_cs(L.rope_theta, pos), size_t(cfg_.hd) * 4);
  e.buf(5, s.kc[size_t(li)]); e.buf(6, s.vc[size_t(li)]);
  e.buf(7, ao_); e.buf(8, part_o_); e.buf(9, part_ml_); e.buf(10, acnt_);
  e.val(11, ap);
  e.dispatch(S, uint32_t(cfg_.hkv), 1, 128);
  if (ap.split && S > 1) {
    e.use(pipe("mg_attn_d2_merge"));
    e.buf(3, gate_); e.buf(7, ao_); e.buf(8, part_o_); e.buf(9, part_ml_); e.val(11, ap);
    e.dispatch(uint32_t(cfg_.hkv), 1, 1, 128);
  }
  enc_mv(e, {seg(&L.o, mh_)}, ao_, nullptr);
  enc_post_norm_add(e, xb, mh_, L.post_attn_norm, 1);
  enc_mv_gu(e, L.mg, L.mu, xb, L.pre_ffn_norm, mh_);
  enc_mv(e, {seg(&L.md, ao_)}, mh_, nullptr);
  enc_post_norm_add(e, xb, ao_, L.post_ffn_norm, 1);
  enc_capture(e, li, xb, pos, 1);
}

// ---- verify & KFlash tree verify (R = 2..tree_rows_, MMA + M5 tensor_ops GEMMs) ----

bool MuseGlimmer::enc_x8(Encoder& e, const Buffer& x, int R, int K, const Tensor* norm, bool tw) {
  const bool wt = tw && qmt_ && v8_knobs().tw && K % 256 == 0 && size_t((R + 7) / 8) * 8 * size_t(K) * 2 <= v8tt_.size;
  const kp::X8Prep p{uint32_t(K), uint32_t(R), uint32_t(K), norm ? 1u : 0u, 0u, cfg_.eps, uint32_t(K), 0u, 1u,
                     wt ? 1u : 0u};
  e.use(pipe(K % 256 == 0 ? "x8_prep2" : "x8_prep"));
  e.buf(0, x); e.buf(1, norm ? norm->buf : x); e.buf(2, v8t_); e.buf(3, v8s_); e.buf(4, x);
  e.val(5, p); e.buf(6, v8tl_); e.buf(7, v8sl_); e.buf(8, wt ? v8tt_ : v8tl_);
  e.dispatch(K % 256 == 0 ? uint32_t(K / 256) : 8u, uint32_t((R + 7) / 8), 1, 256);
  return wt;
}

void MuseGlimmer::enc_qmm8(Encoder& e, const std::vector<V8Seg>& segs, int R, const Buffer& table, const Buffer& sums,
                           const Buffer* tt) {
  if (segs.empty() || segs.size() > 4) fatal("MuseGlimmer qmm8: %zu segs", segs.size());
  for (size_t i = 1; i < segs.size(); ++i) {
    if (!segs[i].L->same_format(*segs[0].L)) {
      std::vector<V8Seg> same, rest;
      for (const auto& sg : segs) (sg.L->same_format(*segs[0].L) ? same : rest).push_back(sg);
      enc_qmm8(e, same, R, table, sums, tt);
      enc_qmm8(e, rest, R, table, sums, tt);
      return;
    }
  }
  const QLinear& f0 = *segs[0].L;
  const uint32_t K = f0.K, nt = uint32_t((R + 7) / 8);
  uint32_t Ntot = 0;
  for (const auto& sg : segs) Ntot += sg.L->N;

  if (tt && f0.q4() && K % 64 == 0 && qmt_ && v8_knobs().tw) {
    const V8tPlan pl = mg_v8t_plan(Ntot, K);
    const bool pair = nt > 1;
    kp::Qmm8 p{};
    p.K = K; p.R = uint32_t(R); p.nseg = uint32_t(segs.size()); p.ks = uint32_t(pl.ks);
    uint32_t tg = 0;
    const std::string name =
        std::string(pl.pf ? (pair ? "qmm8t2p" : "qmm8tp") : (pair ? "qmm8t2" : "qmm8t")) + "_b4_nt" + std::to_string(pl.nt);
    e.use(pipe(name));
    for (size_t i = 0; i < 4; ++i) {
      const V8Seg& sg = segs[std::min(i, segs.size() - 1)];
      if (i < segs.size()) {
        p.N[i] = sg.L->N; p.y_ld[i] = sg.y_ld ? sg.y_ld : sg.L->N; p.add[i] = sg.add ? 1u : 0u;
        p.tg_begin[i] = tg;
        tg += (sg.L->N + uint32_t(pl.nt) - 1) / uint32_t(pl.nt);
      }
      e.buf(int(i * 4 + 0), sg.L->w->buf); e.buf(int(i * 4 + 1), sg.L->s->buf);
      e.buf(int(i * 4 + 2), sg.L->b->buf); e.buf(int(i * 4 + 3), sg.y);
    }
    p.tg_begin[segs.size()] = tg;
    e.buf(16, *tt); e.buf(17, sums); e.val(18, p);
    e.dispatch(tg * (pair ? (nt + 1) / 2 : nt), 1, 1, 32 * uint32_t(pl.ks));
    return;
  }

  if (!f0.q4() && !f0.q8()) {
    V8Plan pl = mg_v8_plan(Ntot, K, 1);
    pl.nf = std::min(pl.nf, 2);
    if (pl.cs * pl.ks > 8) pl.ks = 8, pl.cs = 1;
    kp::Qmm8 p{};
    p.K = K; p.R = uint32_t(R); p.nseg = uint32_t(segs.size()); p.ks = uint32_t(pl.ks);
    uint32_t tg = 0;
    e.use(pipe("qmm8g_" + f0.fmt() + "_nf" + std::to_string(pl.nf)));
    for (size_t i = 0; i < 4; ++i) {
      const V8Seg& sg = segs[std::min(i, segs.size() - 1)];
      if (i < segs.size()) {
        p.N[i] = sg.L->N; p.y_ld[i] = sg.y_ld ? sg.y_ld : sg.L->N; p.add[i] = sg.add ? 1u : 0u;
        p.tg_begin[i] = tg;
        const uint32_t blocks = (sg.L->N + uint32_t(8 * pl.nf) - 1) / uint32_t(8 * pl.nf);
        tg += (blocks + uint32_t(pl.cs) - 1) / uint32_t(pl.cs);
      }
      e.buf(int(i * 4 + 0), sg.L->w->buf); e.buf(int(i * 4 + 1), sg.L->s->buf);
      e.buf(int(i * 4 + 2), sg.L->b->buf); e.buf(int(i * 4 + 3), sg.y);
    }
    p.tg_begin[segs.size()] = tg;
    e.buf(16, table); e.buf(17, sums); e.val(18, p);
    e.dispatch(tg * nt, 1, 1, 32 * uint32_t(pl.cs * pl.ks));
    return;
  }

  V8Plan pl = mg_v8_plan(Ntot, K, f0.bits == 8 ? 1 : 2);
  if (f0.bits == 8) pl.nf = std::min(pl.nf, 2);
  const bool pair = (K / 64) % 2 == 0;
  std::string pre = f0.bits == 4 ? (pair ? "qmm8snb" : "qmm8sn") : "qmm8";
  if (pl.cs * pl.ks > 8) {
    if (pre == "qmm8snb" && (pl.nf == 1 || pl.nf == 2)) pre += "16";
    else pl.ks = 8, pl.cs = 1;
  }
  kp::Qmm8 p{};
  p.K = K; p.R = uint32_t(R); p.nseg = uint32_t(segs.size()); p.ks = uint32_t(pl.ks);
  uint32_t tg = 0;
  e.use(pipe(pre + "_b" + std::to_string(f0.bits) + "_nf" + std::to_string(pl.nf)));
  for (size_t i = 0; i < 4; ++i) {
    const V8Seg& sg = segs[std::min(i, segs.size() - 1)];
    if (i < segs.size()) {
      p.N[i] = sg.L->N; p.y_ld[i] = sg.y_ld ? sg.y_ld : sg.L->N; p.add[i] = sg.add ? 1u : 0u;
      p.tg_begin[i] = tg;
      const uint32_t blocks = (sg.L->N + uint32_t(8 * pl.nf) - 1) / uint32_t(8 * pl.nf);
      tg += (blocks + uint32_t(pl.cs) - 1) / uint32_t(pl.cs);
    }
    e.buf(int(i * 4 + 0), sg.L->w->buf); e.buf(int(i * 4 + 1), sg.L->s->buf);
    e.buf(int(i * 4 + 2), sg.L->b->buf); e.buf(int(i * 4 + 3), sg.y);
  }
  p.tg_begin[segs.size()] = tg;
  e.buf(16, table); e.buf(17, sums); e.val(18, p); e.buf(19, table); e.buf(20, sums);
  e.dispatch(tg * nt, 1, 1, 32 * uint32_t(pl.cs * pl.ks));
}

void MuseGlimmer::enc_swiglu_x8(Encoder& e, const Buffer& g, const Buffer& u, int R, bool write_t) {
  const kp::SwigluX8 p{uint32_t(cfg_.intermediate), uint32_t(R), write_t ? 1u : 0u};
  e.use(pipe("swiglu_x8"));
  e.buf(0, g); e.buf(1, u); e.buf(2, v8t_); e.buf(3, v8s_); e.val(4, p); e.buf(5, write_t ? v8tt_ : v8tl_);
  e.dispatch(uint32_t(cfg_.intermediate / 256), uint32_t((R + 7) / 8), 1, 256);
}

void MuseGlimmer::enc_layer_verify(Encoder& e, Seq& s, int li, int pos, int R) {
  const MuseGlimmerLayer& L = layers_[size_t(li)];
  const uint32_t D = uint32_t(cfg_.hidden), I = uint32_t(cfg_.intermediate), QD = uint32_t(cfg_.hq * cfg_.hd);
  const bool ring = L.kind == 'S', tree = v8_tree_ != nullptr;
  const uint32_t rows = uint32_t(cache_rows(s, li));
  const uint32_t win = ring ? uint32_t(cfg_.window) : 0u;
  const uint32_t k0 = win && uint32_t(pos) + 1 > win ? uint32_t(pos) + 1 - win : 0u;

  const bool tq = enc_x8(e, x_, R, int(D), L.in_norm, true);
  enc_qmm8(e, {seg(&L.q, q_), seg(&L.k, k_), seg(&L.v, v_), seg(&L.gate, gate_)}, R, v8t_, v8s_, tq ? &v8tt_ : nullptr);

  const kp::MgPrep pp{uint32_t(R), uint32_t(pos), uint32_t(cfg_.hq), uint32_t(cfg_.hkv), rows, ring ? 1u : 0u,
                      L.rope_theta > 0.0 ? 1u : 0u, 0u, tree ? 1u : 0u, cfg_.eps};
  e.use(pipe("mg_prep"));
  e.buf(0, q_); e.buf(1, k_); e.buf(2, v_); e.buf(3, q_);
  e.buf(4, L.rope_theta > 0.0 ? rope_inv_buf(L.rope_theta) : q_);
  e.buf(5, s.kc[size_t(li)]); e.buf(6, s.vc[size_t(li)]);
  e.val(7, pp); e.buf(8, tree ? *v8_tree_ : q_);
  e.dispatch(uint32_t(cfg_.hq + 2 * cfg_.hkv), uint32_t(R), 1, 32u);

  const uint32_t Lk = uint32_t(pos + R) - k0;
  uint32_t chunk = std::max<uint32_t>(64, (Lk + gpu_cores() - 1) / gpu_cores());
  chunk = std::max(chunk, (Lk + 63) / 64);
  chunk = (chunk + 31) / 32 * 32;
  const uint32_t nch = (Lk + chunk - 1) / chunk;
  const kp::MgAttn ap{uint32_t(R), uint32_t(pos), uint32_t(cfg_.hq), uint32_t(cfg_.hkv), rows, ring ? 1u : 0u, win, k0,
                      chunk, nch, cfg_.qk_scale};
  if (qmt_ && !small_tiles()) {
    e.use(pipe(tree ? "mg_attn_t_tree" : "mg_attn_t_rows"));
    e.buf(0, q_); e.buf(1, s.kc[size_t(li)]); e.buf(2, s.vc[size_t(li)]);
    e.buf(3, part_o_); e.buf(4, part_ml_); e.val(5, ap); e.buf(6, tree ? *v8_tree_ : part_ml_);
    e.dispatch(nch, uint32_t(cfg_.hkv), uint32_t((R + 7) / 8), 256);
  } else if (tree) {
    e.use(pipe(small_tiles() ? "mg_attn_partial_tree_k16" : "mg_attn_partial_tree"));
    e.buf(0, q_); e.buf(1, s.kc[size_t(li)]); e.buf(2, s.vc[size_t(li)]);
    e.buf(3, part_o_); e.buf(4, part_ml_); e.val(5, ap); e.buf(6, *v8_tree_);
    e.dispatch(nch, uint32_t(cfg_.hkv), uint32_t(R), 32 * uint32_t(cfg_.hq / cfg_.hkv));
  } else if (R <= kMaxVerify) {
    const bool k16 = small_tiles() || current_device().chip == ChipClass::kLegacy;
    e.use(pipe(k16 ? "mg_attn_partial_rows_k16" : "mg_attn_partial_rows"));
    e.buf(0, q_); e.buf(1, s.kc[size_t(li)]); e.buf(2, s.vc[size_t(li)]);
    e.buf(3, part_o_); e.buf(4, part_ml_); e.val(5, ap);
    e.dispatch(nch, uint32_t(cfg_.hkv) * 2u, 1, 256);
  } else {
    e.use(pipe(small_tiles() ? "mg_attn_partial_k16" : "mg_attn_partial"));
    e.buf(0, q_); e.buf(1, s.kc[size_t(li)]); e.buf(2, s.vc[size_t(li)]);
    e.buf(3, part_o_); e.buf(4, part_ml_); e.val(5, ap); e.buf(6, part_ml_);
    e.dispatch(nch, uint32_t(cfg_.hkv), uint32_t(R), 32 * uint32_t(cfg_.hq / cfg_.hkv));
  }
  e.use(pipe("mg_attn_reduce_gate"));
  e.buf(0, part_o_); e.buf(1, part_ml_); e.buf(2, gate_); e.buf(3, ao_); e.val(4, ap);
  e.dispatch(uint32_t(cfg_.hq), uint32_t(R), 1, uint32_t(cfg_.hd));

  const bool to = enc_x8(e, ao_, R, int(QD), nullptr, true);
  enc_qmm8(e, {seg(&L.o, mh_)}, R, v8t_, v8s_, to ? &v8tt_ : nullptr);
  enc_post_norm_add(e, x_, mh_, L.post_attn_norm, R);

  const bool tm = enc_x8(e, x_, R, int(D), L.pre_ffn_norm, true);
  enc_qmm8(e, {seg(&L.mg, mh_), seg(&L.mu, mu_)}, R, v8t_, v8s_, tm ? &v8tt_ : nullptr);
  const bool td = qmt_ && v8_knobs().tw && L.md.q4() && I % 256 == 0;
  if (I % 256 == 0) {
    enc_swiglu_x8(e, mh_, mu_, R, td);
  } else {
    const uint32_t n = uint32_t(R) * I;
    e.use(pipe("swiglu_f32"));
    e.buf(0, mh_); e.buf(1, mu_); e.buf(2, mh_); e.val(3, n);
    e.dispatch((n + 255) / 256, 1, 1, 256);
    enc_x8(e, mh_, R, int(I), nullptr, td);
  }
  enc_qmm8(e, {seg(&L.md, ao_)}, R, v8t_, v8s_, td ? &v8tt_ : nullptr);
  enc_post_norm_add(e, x_, ao_, L.post_ffn_norm, R);
  enc_capture(e, li, x_, pos, R);
}

// ---- prefill (T > 1) GEMM & layer encoders ----

void MuseGlimmer::enc_rows_half(Encoder& e, const Buffer& x, const Tensor* norm, const Buffer& y, int T) {
  const kp::Rows p{uint32_t(cfg_.hidden), norm ? 1u : 0u, cfg_.eps};
  e.use(pipe("rows_to_half"));
  e.buf(0, x); e.buf(1, norm ? norm->buf : x); e.buf(2, y); e.val(3, p);
  e.dispatch(uint32_t(T), 1, 1, 256);
}

void MuseGlimmer::enc_gemm(Encoder& e, const QLinear& W, const Buffer& xh, const Buffer& y, int M, bool add) {
  const kp::Qmm p{uint32_t(M), W.N, W.K, W.K, W.N, add ? 1u : 0u, uint32_t(std::max(W.gs, 1)), 0, 0};
  if (W.q4() && qmt_ && M >= 64) {
    const uint32_t bm = M >= 256 ? 128 : 64;
    e.use(pipe(bm == 128 ? "qmt_m128_n64" : "qmt_m64_n64"));
    e.buf(0, xh); e.buf(1, W.w->buf); e.buf(2, W.s->buf); e.buf(3, W.b->buf); e.buf(4, y); e.val(5, p);
    e.dispatch((W.N + 63) / 64, (uint32_t(M) + bm - 1) / bm, 1, 128);
    return;
  }
  if (W.q4()) {
    const bool leg = current_device().chip == ChipClass::kLegacy;
    const char* n = M <= 8   ? "qmr_k64_w12_m8_n64"
                    : M < 64 ? "qmr_k64_w14_m16_n64"
                    : leg    ? "qmr_k64_w12_m32_n64"
                             : "qmr_k32_w14_m32_n128";
    const uint32_t bm = M <= 8 ? 8 : M < 64 ? 16 : 32;
    const uint32_t bn = (M < 64 || leg) ? 64 : 128;
    const uint32_t th = (M <= 8 || (M >= 64 && leg)) ? 64 : 128;
    e.use(pipe(n));
    e.buf(0, xh); e.buf(1, W.w->buf); e.buf(2, W.s->buf); e.buf(3, W.b->buf); e.buf(4, y); e.val(5, p);
    e.dispatch((W.N + bn - 1) / bn, (uint32_t(M) + bm - 1) / bm, 1, th);
    return;
  }
  if (W.q8()) {
    const bool small = M < 64 || W.N <= 64;
    const uint32_t bm = small ? 16 : 32, bn = small ? 64 : 128;
    e.use(pipe(small ? "qmr8_k32_w14_m16_n64" : "qmr8_k32_w14_m32_n128"));
    e.buf(0, xh); e.buf(1, W.w->buf); e.buf(2, W.s->buf); e.buf(3, W.b->buf); e.buf(4, y); e.val(5, p);
    e.dispatch((W.N + bn - 1) / bn, (uint32_t(M) + bm - 1) / bm, 1, 128);
    return;
  }
  std::string n = "qrf_" + W.fmt();
  uint32_t bm = 32, bn = 128, th = 128;
  bool mfast = false;
  if (M <= 8) n += "_m8_n64", bm = 8, bn = 64, th = 64;
  else if (M < 64 || W.N <= 64) n += "_m16_n64", bm = 16, bn = 64;
  else if (W.dense()) n += "_m32_n128_mf", mfast = true;
  else n += "_m32_n128";
  e.use(pipe(n));
  e.buf(0, xh); e.buf(1, W.w->buf); e.buf(2, W.s->buf); e.buf(3, W.b->buf); e.buf(4, y); e.val(5, p);
  const uint32_t nt = (W.N + bn - 1) / bn, mt = (uint32_t(M) + bm - 1) / bm;
  if (mfast) e.dispatch(mt, nt, 1, th);
  else e.dispatch(nt, mt, 1, th);
}

void MuseGlimmer::enc_gemm_gu(Encoder& e, const QLinear& G, const QLinear& U, const Buffer& xh, const Buffer& h,
                              int M) {
  const kp::Qmm p{uint32_t(M), G.N, G.K, G.K, G.N, 0u, uint32_t(std::max(G.gs, 1)), 0, 0};
  if (G.same_format(U)) {
    if (G.q4() && qmt_ && M >= 64) {
      const uint32_t bm = M >= 256 ? 128 : 64;
      e.use(pipe(bm == 128 ? "qmtg_m128_n64" : "qmtg_m64_n64"));
      e.buf(0, xh); e.buf(1, G.w->buf); e.buf(2, G.s->buf); e.buf(3, G.b->buf); e.buf(4, h); e.val(5, p);
      e.buf(6, U.w->buf); e.buf(7, U.s->buf); e.buf(8, U.b->buf);
      e.dispatch((G.N + 31) / 32, (uint32_t(M) + bm - 1) / bm, 1, 128);
      return;
    }
    if (G.q4() || G.q8()) {
      const bool leg = current_device().chip == ChipClass::kLegacy;
      const uint32_t bm = M <= 8 && G.q4() ? 8 : M < 64 ? 16 : 32;
      const uint32_t bn = M <= 8 && G.q4() ? 32 : 64, th = M <= 8 && G.q4() ? 64 : 128;
      const char* n = G.q8() ? (M < 64 ? "qmr8_gu_k32_w14_m16_n64" : "qmr8_gu_k32_w14_m32_n64")
                             : (M <= 8   ? "qmr_gu_k64_w12_m8_n32"
                                : M < 64 ? "qmr_gu_k64_w14_m16_n64"
                                : leg    ? "qmr_gu_k64_w14_m32_n64"
                                         : "qmr_gu_k32_w14_m32_n64");
      e.use(pipe(n));
      e.buf(0, xh); e.buf(1, G.w->buf); e.buf(2, G.s->buf); e.buf(3, G.b->buf); e.buf(4, h); e.val(5, p);
      e.buf(6, U.w->buf); e.buf(7, U.s->buf); e.buf(8, U.b->buf);
      e.dispatch((G.N + bn - 1) / bn, (uint32_t(M) + bm - 1) / bm, 1, th);
      return;
    }
    std::string n = "qrf_gu_" + G.fmt();
    uint32_t bm = 32, bn = 64, th = 128;
    bool mfast = false;
    if (M <= 8) n += "_m8_n32", bm = 8, bn = 32, th = 64;
    else if (M < 64) n += "_m16_n64", bm = 16;
    else if (G.dense()) n += "_m32_n64_mf", mfast = true;
    else n += "_m32_n64";
    e.use(pipe(n));
    e.buf(0, xh); e.buf(1, G.w->buf); e.buf(2, G.s->buf); e.buf(3, G.b->buf); e.buf(4, h); e.val(5, p);
    e.buf(6, U.w->buf); e.buf(7, U.s->buf); e.buf(8, U.b->buf);
    const uint32_t nt = (G.N + bn - 1) / bn, mt = (uint32_t(M) + bm - 1) / bm;
    if (mfast) e.dispatch(mt, nt, 1, th);
    else e.dispatch(nt, mt, 1, th);
    return;
  }
  if (!phg_) {
    const size_t bytes = size_t(tmax_) * size_t(cfg_.intermediate) * 4;
    phg_ = Gpu::get().alloc(bytes, "mg_phg");
    phu_ = Gpu::get().alloc(bytes, "mg_phu");
  }
  enc_gemm(e, G, xh, phg_, M);
  enc_gemm(e, U, xh, phu_, M);
  const uint32_t n = uint32_t(M) * G.N;
  e.use(pipe("swiglu_half"));
  e.buf(0, phg_); e.buf(1, phu_); e.buf(2, h); e.val(3, n);
  e.dispatch((n + 255) / 256, 1, 1, 256);
}

void MuseGlimmer::enc_layer_prefill(Encoder& e, Seq& s, int li, int pos0, int T, bool last_layer) {
  const MuseGlimmerLayer& L = layers_[size_t(li)];
  const bool ring = L.kind == 'S';
  const uint32_t rows = uint32_t(cache_rows(s, li));
  const uint32_t win = ring ? uint32_t(cfg_.window) : 0u;
  enc_gemm(e, L.q, pxh_, pq_, T);
  enc_gemm(e, L.k, pxh_, pk_, T);
  enc_gemm(e, L.v, pxh_, pv_, T);
  enc_gemm(e, L.gate, pxh_, pgate_, T);
  const kp::MgPrep pp{uint32_t(T), uint32_t(pos0), uint32_t(cfg_.hq), uint32_t(cfg_.hkv), rows, ring ? 1u : 0u,
                      L.rope_theta > 0.0 ? 1u : 0u, 1u, 0u, cfg_.eps};
  e.use(pipe("mg_prep"));
  e.buf(0, pq_); e.buf(1, pk_); e.buf(2, pv_); e.buf(3, pq_);
  e.buf(4, L.rope_theta > 0.0 ? rope_inv_buf(L.rope_theta) : pq_);
  e.buf(5, pck_); e.buf(6, pcv_); e.val(7, pp); e.buf(8, pq_);
  e.dispatch(uint32_t(cfg_.hq + 2 * cfg_.hkv), uint32_t(T), 1, 32u);
  const kp::MgAttnPf ap{uint32_t(T), uint32_t(pos0), uint32_t(cfg_.hq), uint32_t(cfg_.hkv), rows, ring ? 1u : 0u, win,
                        cfg_.qk_scale};
  if (qmt_) {
    const uint32_t ns = small_tiles() ? 4u : 8u;
    e.use(pipe(small_tiles() ? "qattn_mg_s4k16" : "qattn_mg_s8k32p"));
    e.buf(0, pq_); e.buf(1, s.kc[size_t(li)]); e.buf(2, s.vc[size_t(li)]);
    e.buf(3, pck_); e.buf(4, pcv_); e.buf(5, pgate_); e.buf(6, pao_); e.val(7, ap);
    e.dispatch((uint32_t(T) + ns - 1) / ns, uint32_t(cfg_.hkv), 1, 32 * ns);
  } else {
    const bool k16 = small_tiles() || current_device().chip == ChipClass::kLegacy;
    e.use(pipe(k16 ? "mg_attn_prefill_k16" : "mg_attn_prefill"));
    e.buf(0, pq_); e.buf(1, s.kc[size_t(li)]); e.buf(2, s.vc[size_t(li)]);
    e.buf(3, pck_); e.buf(4, pcv_); e.buf(5, pgate_); e.buf(6, pao_); e.val(7, ap);
    e.dispatch((uint32_t(T) + 7) / 8, uint32_t(cfg_.hkv) * 2u, 1, 256);
  }
  const uint32_t t0 = ring && T > ring_rows_ ? uint32_t(T - ring_rows_) : 0u;
  const kp::MgStore sp{uint32_t(T), t0, uint32_t(pos0), uint32_t(cfg_.hkv), rows, ring ? 1u : 0u};
  e.use(pipe("mg_kv_store"));
  e.buf(0, pck_); e.buf(1, pcv_); e.buf(2, s.kc[size_t(li)]); e.buf(3, s.vc[size_t(li)]); e.val(4, sp);
  e.dispatch(uint32_t(T) - t0, uint32_t(2 * cfg_.hkv), 1, uint32_t(cfg_.hd));
  enc_gemm(e, L.o, pao_, po_, T);
  enc_post_norm_add(e, px_, po_, L.post_attn_norm, T, L.pre_ffn_norm, &pxh_);
  enc_gemm_gu(e, L.mg, L.mu, pxh_, ph_, T);
  enc_gemm(e, L.md, ph_, po_, T);
  const Tensor* next_in = last_layer ? nullptr : layers_[size_t(li + 1)].in_norm;
  enc_post_norm_add(e, px_, po_, L.post_ffn_norm, T, next_in, next_in ? &pxh_ : nullptr);
  enc_capture(e, li, px_, pos0, T);
  if (T >= 256) e.split();
}

void MuseGlimmer::enc_prefill_rows(Encoder& e, Seq& s, int pos0, int T, bool last_row_only, bool need_last) {
  alloc_prefill();
  enc_embed(e, s.tok, pos0, T, px_);
  enc_rms_norm_inplace(e, px_, T, cfg_.eps);
  enc_rows_half(e, px_, layers_[0].in_norm, pxh_, T);
  const int last_li = cfg_.layers - 1;
  const bool cap_last = cap_ && last_li < int(cap_->slot.size()) && cap_->slot[size_t(last_li)] >= 0;
  const bool slim_last = last_row_only && !cap_last;
  for (int l = 0; l < cfg_.layers; ++l) {
    if (slim_last && l == last_li) {
      // Final layer of prefill when nothing reads rows 0..T-2: compute K/V for surviving cache rows only,
      // then run the single last row through the decode path if logits will be sampled.
      const MuseGlimmerLayer& L = layers_[size_t(l)];
      const bool ring = L.kind == 'S';
      const uint32_t rows = uint32_t(cache_rows(s, l));
      const int t0 = ring && T > ring_rows_ ? (T - ring_rows_) : 0;
      const int nkv = T - t0;
      const size_t h_row = size_t(cfg_.hidden) * 2;
      const Buffer xh_kv = t0 > 0 ? pxh_.view(size_t(t0) * h_row, size_t(nkv) * h_row) : pxh_;
      enc_gemm(e, L.k, xh_kv, pk_, nkv);
      enc_gemm(e, L.v, xh_kv, pv_, nkv);
      const kp::MgPrep pp{uint32_t(nkv), uint32_t(pos0 + t0), 0u, uint32_t(cfg_.hkv), rows, ring ? 1u : 0u,
                          L.rope_theta > 0.0 ? 1u : 0u, 0u, 0u, cfg_.eps};
      e.use(pipe("mg_prep"));
      e.buf(0, pq_); e.buf(1, pk_); e.buf(2, pv_); e.buf(3, pq_);
      e.buf(4, L.rope_theta > 0.0 ? rope_inv_buf(L.rope_theta) : pq_);
      e.buf(5, s.kc[size_t(l)]); e.buf(6, s.vc[size_t(l)]); e.val(7, pp); e.buf(8, pq_);
      e.dispatch(uint32_t(2 * cfg_.hkv), uint32_t(nkv), 1, 32u);
      if (need_last) {
        const size_t f_row = size_t(cfg_.hidden) * 4;
        const Buffer last_x = px_.view(size_t(T - 1) * f_row, f_row);
        enc_layer_decode(e, s, l, pos0 + T - 1, &last_x);
      }
      break;
    }
    enc_layer_prefill(e, s, l, pos0, T, l + 1 == cfg_.layers);
  }
}

// ---- Model & DFlashTarget entry points ----

void MuseGlimmer::enc_sample(Encoder& e, const Buffer& lrow, const Buffer& tokens, int out_index,
                             const SamplingParams& sp, uint32_t step) {
  if (full_vocab(sp)) {
    enc_sample_full(e, lrow, uint32_t(cfg_.vocab), tokens, out_index, sprob_, sp, step);
    return;
  }
  const uint32_t K = topk_k(sp), V = uint32_t(cfg_.vocab);
  const kp::TopkStage ts{V, K, topk_chunk(K)};
  const uint32_t ntg = topk_lists(V, K);
  e.use(pipe("topk_stage1"));
  e.buf(0, lrow); e.buf(1, cand_v_); e.buf(2, cand_i_); e.val(3, ts);
  e.dispatch(ntg, 1, 1, topk_threads(K));
  const kp::Sample p2{ntg * K, K, sp.temperature, sp.top_p, sp.seed, step, uint32_t(out_index)};
  e.use(pipe("sample_stage2"));
  e.buf(0, cand_v_); e.buf(1, cand_i_); e.buf(2, tokens); e.buf(3, sprob_); e.val(4, p2);
  e.dispatch(1, 1, 1, 1024);
}

void MuseGlimmer::encode_step(Encoder& e, Seq& s, int pos, const SamplingParams& sp, uint32_t step, bool sample) {
  enc_embed(e, s.tok, pos, 1, x_);
  enc_rms_norm_inplace(e, x_, 1, cfg_.eps);
  for (int l = 0; l < cfg_.layers; ++l) enc_layer_decode(e, s, l, pos);
  if (!sample) return;
  enc_mv(e, {seg(&head_, logits_)}, x_, final_norm_);
  enc_logit_post(e, logits_, 1);
  enc_logit_mask(e, s, logits_, 1, cfg_.vocab, cfg_.vocab);
  enc_sample(e, logits_, s.tok, pos + 1, sp, step);
}

void MuseGlimmer::encode_prefill(Encoder& e, Seq& s, int pos0, int T, const SamplingParams& sp, uint32_t step,
                                 bool sample, Checkpoint* snap, int snap_row) {
  (void)snap;
  (void)snap_row;
  if (T > tmax_) fatal("MuseGlimmer: prefill %d > chunk %d", T, tmax_);
  const size_t row = size_t(cfg_.hidden) * 4;
  Buffer last;
  if (T == 1) {
    enc_embed(e, s.tok, pos0, 1, x_);
    enc_rms_norm_inplace(e, x_, 1, cfg_.eps);
    for (int l = 0; l < cfg_.layers; ++l) enc_layer_decode(e, s, l, pos0);
    last = x_;
  } else if (T <= kMaxVerify) {
    enc_embed(e, s.tok, pos0, T, x_);
    enc_rms_norm_inplace(e, x_, T, cfg_.eps);
    for (int l = 0; l < cfg_.layers; ++l) enc_layer_verify(e, s, l, pos0, T);
    last = x_.view(size_t(T - 1) * row, row);
  } else {
    enc_prefill_rows(e, s, pos0, T, /*last_row_only=*/true, /*need_last=*/sample);
    last = px_.view(size_t(T - 1) * row, row);
  }
  if (!sample) return;
  enc_mv(e, {seg(&head_, logits_)}, last, final_norm_);
  enc_logit_post(e, logits_, 1);
  enc_logit_mask(e, s, logits_, 1, cfg_.vocab, cfg_.vocab);
  enc_sample(e, logits_, s.tok, pos0 + T, sp, step);
}

void MuseGlimmer::encode_verify(Encoder& e, Seq& s, int pos, int R, const SamplingParams& sp, uint32_t step, bool v8) {
  (void)v8;
  if (R < 1 || R > tree_rows_) fatal("MuseGlimmer verify: R=%d (max %d)", R, tree_rows_);
  const bool tree = v8_tree_ != nullptr;
  enc_embed(e, s.tok, pos, R, x_);
  enc_rms_norm_inplace(e, x_, R, cfg_.eps);
  for (int l = 0; l < cfg_.layers; ++l) enc_layer_verify(e, s, l, pos, R);
  const bool tl = enc_x8(e, x_, R, cfg_.hidden, final_norm_, true);
  enc_qmm8(e, {seg(&head_, logits_)}, R, v8t_, v8s_, tl ? &v8tt_ : nullptr);
  enc_logit_post(e, logits_, R);
  enc_logit_mask(e, s, logits_, R, cfg_.vocab, cfg_.vocab);
  const uint32_t V = uint32_t(cfg_.vocab), K = topk_k(sp), chunk = topk_chunk(K), ntg = topk_lists(V, K);
  const kp::TopkStage ts{V, K, chunk};
  e.use(pipe(tree ? "topk_stage1_rows_tree" : "topk_stage1_rows"));
  e.buf(0, logits_); e.buf(1, cand_v_); e.buf(2, cand_i_); e.val(3, ts);
  if (tree) e.buf(4, *v8_tree_);
  e.dispatch(ntg, uint32_t(R), 1, topk_threads(K));
  const kp::SampleRows sr{ntg * K, K, sp.temperature, sp.top_p, sp.seed, step, 0, 0, 0, 0};
  e.use(pipe(tree ? "sample_stage2_rows_tree" : "sample_stage2_rows"));
  e.buf(0, cand_v_); e.buf(1, cand_i_); e.buf(2, samp_); e.val(3, sr); e.buf(4, cand_i_);
  if (tree) e.buf(5, *v8_tree_);
  e.dispatch(uint32_t(R), 1, 1, 1024);
}

void MuseGlimmer::encode_kv_tree_compact(Encoder& e, Seq& s, int pos, const Buffer& tree) {
  for (int l = 0; l < cfg_.layers; ++l) {
    const bool ring = cfg_.kind[size_t(l)] == 'S';
    const kp::MgStore p{0u, 0u, uint32_t(pos), uint32_t(cfg_.hkv), uint32_t(cache_rows(s, l)), ring ? 1u : 0u};
    e.use(pipe("mg_kv_tree_compact"));
    e.buf(0, s.kc[size_t(l)]); e.buf(1, s.vc[size_t(l)]); e.buf(2, tree); e.val(3, p);
    e.dispatch(uint32_t(2 * cfg_.hkv), 1, 1, uint32_t(cfg_.hd));
  }
}

uint32_t MuseGlimmer::verify_candidates(const SamplingParams& sp) const {
  const uint32_t K = topk_k(sp);
  return topk_lists(uint32_t(cfg_.vocab), K) * K;
}

void MuseGlimmer::encode_dflash_qmm8(Encoder& e, const std::vector<V8Seg>& segs, int R, const Buffer& table,
                                     const Buffer& sums) {
  enc_qmm8(e, segs, R, table, sums, nullptr);
}

bool MuseGlimmer::encode_dflash_gu8(Encoder& e, const QLinear& gate, const QLinear& up, const Buffer& table,
                                    const Buffer& sums, const Buffer& h, const Buffer& hs, int R,
                                    const PackedCoeffBuffers& gp, const PackedCoeffBuffers& up_p) {
  (void)gp;
  (void)up_p;
  if (gate.N > uint32_t(cfg_.intermediate) || R > tree_rows_) return false;
  enc_qmm8(e, {seg(&gate, mh_, gate.N), seg(&up, mu_, up.N)}, R, table, sums, nullptr);
  const kp::SwigluX8 p{gate.N, uint32_t(R), 0u};
  e.use(pipe("swiglu_x8"));
  e.buf(0, mh_); e.buf(1, mu_); e.buf(2, h); e.buf(3, hs); e.val(4, p); e.buf(5, v8tl_);
  e.dispatch(gate.N / 256, uint32_t((R + 7) / 8), 1, 256);
  return false;
}

void MuseGlimmer::encode_logits_rows(Encoder& e, Seq& s, int pos0, int T, const Buffer& out) {
  if (T <= 0 || T > tmax_) fatal("MuseGlimmer encode_logits_rows: T=%d", T);
  if (T == 1) {
    enc_embed(e, s.tok, pos0, 1, x_);
    enc_rms_norm_inplace(e, x_, 1, cfg_.eps);
    for (int l = 0; l < cfg_.layers; ++l) enc_layer_decode(e, s, l, pos0);
    enc_mv(e, {seg(&head_, out)}, x_, final_norm_);
    enc_logit_post(e, out, 1);
    return;
  }
  if (T <= tree_rows_) {
    enc_embed(e, s.tok, pos0, T, x_);
    enc_rms_norm_inplace(e, x_, T, cfg_.eps);
    for (int l = 0; l < cfg_.layers; ++l) enc_layer_verify(e, s, l, pos0, T);
    const bool tl = enc_x8(e, x_, T, cfg_.hidden, final_norm_, true);
    enc_qmm8(e, {seg(&head_, out)}, T, v8t_, v8s_, tl ? &v8tt_ : nullptr);
    enc_logit_post(e, out, T);
    return;
  }
  enc_prefill_rows(e, s, pos0, T);
  enc_rows_half(e, px_, final_norm_, pxh_, T);
  enc_gemm(e, head_, pxh_, out, T);
  enc_logit_post(e, out, T);
}

}  // namespace ni
