// Muse Glimmer model loader, memory planner, KV cache (SWA rings + growing full-attention caches), and checkpoints.
#include "model/muse_glimmer.h"

#include "engine/device_profile.h"
#include "model/qwen35.h"
#include "model/kv_grow.h"
#include "model/sampler.h"
#include "util/bf16.h"
#include "util/json_file.h"
#include "util/log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <set>
#include <unordered_map>

namespace ni {

extern const char* const kMuseGlimmerKernelSource;
extern const char* const kTensorKernelSource;

namespace {

using json = nlohmann::json;

bool is_vision_tensor(const std::string& name) {
  return name.find("vision_tower") != std::string::npos || name.find("vision_model") != std::string::npos ||
         name.find("vision_adapter") != std::string::npos || name.find("vision_projection") != std::string::npos ||
         name.find("multi_modal_projector") != std::string::npos;
}

}  // namespace

Pipeline MuseGlimmer::pipe(const std::string& n) {
  static std::mutex mu;
  static std::unordered_map<std::string, Pipeline> cache;
  std::lock_guard<std::mutex> lk(mu);
  auto it = cache.find(n);
  if (it == cache.end()) it = cache.emplace(n, Gpu::get().pipeline(n)).first;
  return it->second;
}

// ---- config & memory plan ----

bool MuseGlimmer::is_model(const std::string& dir) {
  const auto j = json_file(dir + "/config.json");
  return j && is_muse_glimmer_config(*j);
}

MuseGlimmerConfig MuseGlimmer::read_config(const std::string& dir) {
  const auto j = json_file(dir + "/config.json");
  if (!j) fatal("MuseGlimmer: cannot read %s/config.json", dir.c_str());
  const auto g = json_file(dir + "/generation_config.json");
  MuseGlimmerConfig c;
  const std::string err = parse_muse_glimmer_config(*j, g ? *g : json(), c);
  if (!err.empty()) fatal("MuseGlimmer (%s): %s", dir.c_str(), err.c_str());
  return c;
}

size_t MuseGlimmer::kv_per_pos(const MuseGlimmerConfig& c) {
  const size_t full = size_t(std::count(c.kind.begin(), c.kind.end(), 'F'));
  return full * 2 * size_t(c.hkv) * kv_row_bytes(c.hd);
}

size_t MuseGlimmer::ring_bytes(const MuseGlimmerConfig& c) {
  const size_t swa = size_t(std::count(c.kind.begin(), c.kind.end(), 'S'));
  return swa * 2 * size_t(c.hkv) * size_t(muse_glimmer_ring_rows(c.window)) * kv_row_bytes(c.hd);
}

uint32_t MuseGlimmer::kf_dense_rows() {
  uint32_t mask = (1u << (kMaxVerify - 1));
  if (const char* r = getenv("NI_KFLASH_ROWS"); r && *r) {
    uint32_t m = 0;
    for (const char* c = r; *c;) {
      const int n = atoi(c);
      if (n == 8 || n == 16 || n == 32) m |= 1u << (n - 1);
      else fatal("NI_KFLASH_ROWS=%s: values must be 8, 16 or 32", r);
      while (*c && *c != ',') ++c;
      if (*c == ',') ++c;
    }
    if (m) return m;
  }
  return mask;
}

MemPlan MuseGlimmer::plan(const std::string& path, int prefill_chunk) {
  const MuseGlimmerConfig c = read_config(path);
  const SafetensorsIndex idx(path);
  MemPlan m;
  size_t embed_bytes = 0, head_bytes = 0;
  for (const auto& [name, t] : idx.all()) {
    if (is_vision_tensor(name)) continue;
    m.weights += t.len;
    if (name.find("embed_tokens.") != std::string::npos) embed_bytes += t.len;
    if (name.find("lm_head.") != std::string::npos) head_bytes += t.len;
  }
  const size_t T = size_t(std::max(kMaxVerify, prefill_chunk));
  const size_t D = size_t(c.hidden), I = size_t(c.intermediate), V = size_t(c.vocab);
  const size_t QD = size_t(c.hq) * size_t(c.hd), KD = size_t(c.hkv) * size_t(c.hd);
  const size_t Kmax = std::max({D, I, QD});
  // Decode/verify scratch + prefill chunk scratch
  m.activations = size_t(kMaxVerify) * (D + 2 * QD + 2 * KD + QD + 2 * I + V) * 4 +
                  size_t(kMaxVerify) * Kmax * 4 + (size_t(16) << 20) +
                  T * (D * 4 + D * 2 + 2 * QD * 4 + 2 * KD * 4 + 2 * KD * 2 + QD * 2 + D * 4 + I * 2);
  m.slot_state = 3 * ring_bytes(c);  // live rings + two checkpoint copies
  m.kv_per_pos = kv_per_pos(c);
  m.decode_params = size_t(c.layers) * (D * (3 * QD + 2 * KD) + 3 * D * I) + D * V;
  m.decode_bytes = m.weights > embed_bytes ? (m.weights - embed_bytes) : m.weights;
  const double def_bpw = c.default_bits == 16 ? 2.0 : (c.default_bits + 32.0 / std::max(1, c.default_gs)) / 8.0;
  m.head_row_bytes = head_bytes > 0 ? (head_bytes / V) : size_t(double(D) * def_bpw);
  m.hidden = c.hidden;
  m.layers = c.layers;
  m.ffn = c.intermediate;
  m.dense = true;
  m.ffn_ane = false;
  m.formats = c.default_bits == 16
                  ? "bf16"
                  : std::to_string(c.default_bits) + "-bit group " + std::to_string(c.default_gs) +
                        (c.mod_quant.empty() ? "" : " (mixed)");
  return m;
}

// ---- construction & loading ----

MuseGlimmer::MuseGlimmer(const std::string& path, int prefill_chunk) : path_(path) { load(prefill_chunk); }
MuseGlimmer::~MuseGlimmer() = default;

const Tensor* MuseGlimmer::bf16_copy(const Tensor* t, float offset) {
  const size_t n = size_t(t->numel());
  Buffer b = Gpu::get().alloc(n * 2, "mg_norm", false);
  uint16_t* dst = b.as<uint16_t>();
  if (t->dtype == DType::BF16) {
    const uint16_t* s = t->buf.as<uint16_t>();
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(bf16_to_f32(s[i]) + offset);
  } else if (t->dtype == DType::F32) {
    const float* s = t->buf.as<float>();
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(s[i] + offset);
  } else if (t->dtype == DType::F16) {
    const _Float16* s = t->buf.as<_Float16>();
    for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(float(s[i]) + offset);
  } else {
    fatal("MuseGlimmer: unsupported norm dtype");
  }
  owned_bufs_.push_back(b);
  owned_.push_back(Tensor{b, DType::BF16, t->shape});
  return &owned_.back();
}

QLinear MuseGlimmer::load_linear(const std::string& base, const std::string& canonical) {
  QLinear q;
  const Tensor* w = ws_.find(base + ".weight");
  if (!w) fatal("MuseGlimmer (%s): tensor %s.weight missing", path_.c_str(), base.c_str());
  if (w->shape.size() != 2) fatal("MuseGlimmer (%s): %s.weight is not 2-D", path_.c_str(), base.c_str());
  q.w = w;
  q.N = uint32_t(w->shape[0]);
  const Tensor* s = ws_.find(base + ".scales");
  if (!s) {
    if (w->dtype != DType::BF16)
      fatal("MuseGlimmer (%s): %s.weight has no scales and is not bf16", path_.c_str(), base.c_str());
    q.s = w;
    q.b = w;
    q.bits = 16;
    q.gs = 64;
    q.K = uint32_t(w->shape[1]);
    need_wfmt_ = true;
    return q;
  }
  const Tensor* b = ws_.find(base + ".biases");
  if (!b || (w->dtype != DType::U32 && w->dtype != DType::U8) || s->shape.size() != 2 || b->shape != s->shape)
    fatal("MuseGlimmer (%s): %s is not a valid MLX affine-quantized linear", path_.c_str(), base.c_str());
  q.s = s;
  q.b = b;
  int gs = cfg_.default_gs;
  for (const std::string& key : {base, canonical}) {
    if (auto it = cfg_.mod_quant.find(key); it != cfg_.mod_quant.end()) {
      gs = it->second.second;
      break;
    }
  }
  q.gs = gs;
  q.K = uint32_t(s->shape[1]) * uint32_t(gs);
  const size_t code_bits = size_t(w->shape[1]) * (w->dtype == DType::U8 ? 8 : 32);
  if (code_bits % q.K != 0) fatal("MuseGlimmer (%s): %s codes/scales mismatch", path_.c_str(), base.c_str());
  q.bits = int(code_bits / q.K);
  if (!format_supported(q.bits, q.gs))
    fatal("MuseGlimmer (%s): %s format %s is not supported", path_.c_str(), base.c_str(),
          format_name(q.bits, q.gs).c_str());
  if (!q.q4() && !q.q8()) need_wfmt_ = true;
  return q;
}

void MuseGlimmer::load(int prefill_chunk) {
  const double t0 = now_ms();
  cfg_ = read_config(path_);
  tmax_ = std::max(kMaxVerify, prefill_chunk);
  ring_rows_ = muse_glimmer_ring_rows(cfg_.window);

  Gpu& g = Gpu::get();
  g.compile_extra("muse_glimmer", kMuseGlimmerKernelSource);
  qmt_ = qmt_on();
  if (qmt_) g.compile_extra("tensor", kTensorKernelSource, /*metal4=*/true);
  split_merges_ = nh_merge_path().split || env_on("NI_MG_SPLIT");

  // Skip vision tower weights when loading a multimodal checkpoint (text-only backend).
  ws_.open_dir(path_, [](const std::string& name) { return !is_vision_tensor(name); });

  // Auto-detect tensor prefix across official BF16 and MLX quantized checkpoints.
  if (ws_.find("model.language_model.layers.0.input_layernorm.weight")) {
    model_prefix_ = "model.language_model.";
    head_prefix_ = ws_.find("language_model.lm_head.weight") ? "language_model." : "";
  } else if (ws_.find("language_model.model.layers.0.input_layernorm.weight")) {
    model_prefix_ = "language_model.model.";
    head_prefix_ = ws_.find("language_model.lm_head.weight") ? "language_model." : "";
  } else if (ws_.find("model.layers.0.input_layernorm.weight")) {
    model_prefix_ = "model.";
    head_prefix_ = "";
  } else {
    fatal("MuseGlimmer (%s): could not locate layers.0.input_layernorm.weight", path_.c_str());
  }

  // Auto-detect zero-centered per-layer norms (raw checkpoints need +1.0 folded; pre-shifted ones do not).
  // Final norm (norm.weight) is plain RMSNorm and is NEVER shifted.
  const Tensor* l0_norm = ws_.find(model_prefix_ + "layers.0.input_layernorm.weight");
  zero_centred_norms_ = Qwen35::zero_centred_norm(l0_norm->buf.ptr(), l0_norm->dtype, size_t(l0_norm->numel()));
  const float norm_off = zero_centred_norms_ ? 1.0f : 0.0f;

  auto load_norm = [&](const std::string& name, float off) -> const Tensor* {
    const Tensor* t = ws_.find(name);
    if (!t || t->numel() != cfg_.hidden)
      fatal("MuseGlimmer (%s): norm %s missing or wrong size", path_.c_str(), name.c_str());
    if (off != 0.0f || t->dtype != DType::BF16) return bf16_copy(t, off);
    return t;
  };

  embed_ = load_linear(model_prefix_ + "embed_tokens", "model.embed_tokens");
  if (cfg_.tie_embeddings && !ws_.find(head_prefix_ + "lm_head.weight")) head_ = embed_;
  else head_ = load_linear(head_prefix_ + "lm_head", "lm_head");
  final_norm_ = load_norm(model_prefix_ + "norm.weight", 0.0f);

  if (embed_.N != uint32_t(cfg_.vocab) || embed_.K != uint32_t(cfg_.hidden) || head_.N != uint32_t(cfg_.vocab) ||
      head_.K != uint32_t(cfg_.hidden))
    fatal("MuseGlimmer (%s): embed/lm_head shape mismatch with config", path_.c_str());

  const uint32_t D = uint32_t(cfg_.hidden), I = uint32_t(cfg_.intermediate);
  const uint32_t QD = uint32_t(cfg_.hq * cfg_.hd), KD = uint32_t(cfg_.hkv * cfg_.hd);
  layers_.resize(size_t(cfg_.layers));
  for (int l = 0; l < cfg_.layers; ++l) {
    MuseGlimmerLayer& L = layers_[size_t(l)];
    const std::string p = model_prefix_ + "layers." + std::to_string(l) + ".";
    const std::string cp = "model.layers." + std::to_string(l) + ".";
    L.kind = cfg_.kind[size_t(l)];
    L.rope_theta = cfg_.rope_theta[size_t(l)];
    L.in_norm = load_norm(p + "input_layernorm.weight", norm_off);
    L.post_attn_norm = load_norm(p + "post_attention_layernorm.weight", norm_off);
    L.pre_ffn_norm = load_norm(p + "pre_feedforward_layernorm.weight", norm_off);
    L.post_ffn_norm = load_norm(p + "post_feedforward_layernorm.weight", norm_off);
    L.q = load_linear(p + "self_attn.q_proj", cp + "self_attn.q_proj");
    L.k = load_linear(p + "self_attn.k_proj", cp + "self_attn.k_proj");
    L.v = load_linear(p + "self_attn.v_proj", cp + "self_attn.v_proj");
    const bool has_gate_proj = ws_.find(p + "self_attn.gate_proj.weight") != nullptr;
    L.gate = has_gate_proj ? load_linear(p + "self_attn.gate_proj", cp + "self_attn.gate_proj")
                           : load_linear(p + "self_attn.output_gate", cp + "self_attn.output_gate");
    L.o = load_linear(p + "self_attn.o_proj", cp + "self_attn.o_proj");
    L.mg = load_linear(p + "mlp.gate_proj", cp + "mlp.gate_proj");
    L.mu = load_linear(p + "mlp.up_proj", cp + "mlp.up_proj");
    L.md = load_linear(p + "mlp.down_proj", cp + "mlp.down_proj");
    if (L.q.N != QD || L.q.K != D || L.k.N != KD || L.v.N != KD || L.gate.N != QD || L.o.N != D || L.o.K != QD ||
        L.mg.N != I || L.mu.N != I || L.md.N != D || L.md.K != I)
      fatal("MuseGlimmer (%s): layer %d weight shapes differ from config", path_.c_str(), l);
  }

  if (need_wfmt_) g.compile_formats();
  for (double th : cfg_.rope_theta)
    if (th > 0.0) (void)rope_inv_buf(th);
  cs_scratch_.resize(size_t(cfg_.hd));

  alloc_buffers();
  g.make_resident(ws_.buffers());
  g.make_resident(owned_bufs_);
  const int full_n = int(std::count(cfg_.kind.begin(), cfg_.kind.end(), 'F'));
  logi("MuseGlimmer: %d layers (%d full / %d sliding %d), %s, norms=%s, KV=%s, loaded in %.1f s", cfg_.layers, full_n,
       cfg_.layers - full_n, cfg_.window, formats_summary().c_str(), zero_centred_norms_ ? "1+w" : "plain",
       kv_i8() ? "int8" : "fp16", (now_ms() - t0) / 1000.0);
}

std::string MuseGlimmer::formats_summary() const {
  std::set<std::string> fmts;
  fmts.insert(embed_.name());
  fmts.insert(head_.name());
  for (const auto& L : layers_)
    for (const QLinear* m : {&L.q, &L.k, &L.v, &L.gate, &L.o, &L.mg, &L.mu, &L.md}) fmts.insert(m->name());
  std::string out;
  for (const auto& s : fmts) out += (out.empty() ? "" : ", ") + s;
  return out;
}

const Buffer& MuseGlimmer::rope_inv_buf(double theta) {
  auto it = inv_freqs_.find(theta);
  if (it != inv_freqs_.end()) return it->second;
  Buffer b = Gpu::get().alloc(size_t(cfg_.hd / 2) * 4, "mg_rope_inv", false);
  for (int i = 0; i < cfg_.hd / 2; ++i) b.as<float>()[i] = float(1.0 / std::pow(theta, double(2 * i) / double(cfg_.hd)));
  owned_bufs_.push_back(b);
  return inv_freqs_.emplace(theta, b).first->second;
}

const float* MuseGlimmer::rope_cs(double theta, int pos) {
  const int half = cfg_.hd / 2;
  if (theta <= 0.0) {
    for (int i = 0; i < half; ++i) cs_scratch_[size_t(2 * i)] = 1.0f, cs_scratch_[size_t(2 * i + 1)] = 0.0f;
    return cs_scratch_.data();
  }
  const float* inv = rope_inv_buf(theta).as<float>();
  for (int i = 0; i < half; ++i) {
    const float ang = float(pos) * inv[i];
    cs_scratch_[size_t(2 * i)] = std::cos(ang);
    cs_scratch_[size_t(2 * i + 1)] = std::sin(ang);
  }
  return cs_scratch_.data();
}

void MuseGlimmer::alloc_buffers() {
  Gpu& g = Gpu::get();
  const size_t R = size_t(tree_rows_);
  // Round tile count up to even when >1 so qmm8t2's tile-pair kernel never reads past v8tt_ on odd counts.
  const size_t raw_t8 = (R + 7) / 8;
  const size_t T8 = raw_t8 > 1 && (raw_t8 & 1) ? raw_t8 + 1 : raw_t8;
  const size_t D = size_t(cfg_.hidden), I = size_t(cfg_.intermediate), V = size_t(cfg_.vocab);
  const size_t QD = size_t(cfg_.hq) * size_t(cfg_.hd), KD = size_t(cfg_.hkv) * size_t(cfg_.hd);
  const size_t Kmax = std::max({D, I, QD});
  x_ = g.alloc(R * D * 4, "mg_x");
  q_ = g.alloc(R * QD * 4, "mg_q");
  k_ = g.alloc(R * KD * 4, "mg_k");
  v_ = g.alloc(R * KD * 4, "mg_v");
  gate_ = g.alloc(R * QD * 4, "mg_gate");
  ao_ = g.alloc(R * std::max(QD, D) * 4, "mg_ao");
  mh_ = g.alloc(R * I * 4, "mg_mh");
  mu_ = g.alloc(R * I * 4, "mg_mu");
  logits_ = g.alloc(R * V * 4, "mg_logits");
  v8t_ = g.alloc(T8 * 8 * Kmax * 2, "mg_v8t");
  v8s_ = g.alloc(T8 * (Kmax / 64) * 8 * 4, "mg_v8s");
  v8tt_ = g.alloc(T8 * 8 * Kmax * 2, "mg_v8tt");
  v8tl_ = g.alloc(64, "mg_v8tl");
  v8sl_ = g.alloc(64, "mg_v8sl");
  const size_t pslots = R * size_t(cfg_.hq) * 64;
  part_o_ = g.alloc(pslots * size_t(cfg_.hd) * 4, "mg_part_o");
  part_ml_ = g.alloc(pslots * 2 * 4, "mg_part_ml");
  acnt_ = g.alloc(size_t(cfg_.hkv) * 4, "mg_acnt");
  memset(acnt_.ptr(), 0, acnt_.size);
  const size_t cands = size_t(topk_lists(uint32_t(V), 64)) * 64;
  cand_v_ = g.alloc(R * cands * 4, "mg_cand_v");
  cand_i_ = g.alloc(R * cands * 4, "mg_cand_i");
  samp_ = g.alloc(R * 4, "mg_samp");
  sprob_ = g.alloc(V * 4, "mg_sprob");
}

void MuseGlimmer::set_tree_rows(int rows, bool drafting) {
  (void)drafting;
  rows = std::clamp(((rows + 7) / 8) * 8, kMaxVerify, kMaxTreeRows);
  if (rows <= tree_rows_) return;
  tree_rows_ = rows;
  alloc_buffers();
}

void MuseGlimmer::alloc_prefill() {
  if (px_) return;
  Gpu& g = Gpu::get();
  const size_t T = size_t(tmax_), D = size_t(cfg_.hidden), I = size_t(cfg_.intermediate);
  const size_t QD = size_t(cfg_.hq) * size_t(cfg_.hd), KD = size_t(cfg_.hkv) * size_t(cfg_.hd);
  px_ = g.alloc(T * D * 4, "mg_px");
  pxh_ = g.alloc(T * D * 2, "mg_pxh");
  pq_ = g.alloc(T * QD * 4, "mg_pq");
  pk_ = g.alloc(T * KD * 4, "mg_pk");
  pv_ = g.alloc(T * KD * 4, "mg_pv");
  pgate_ = g.alloc(T * QD * 4, "mg_pgate");
  pck_ = g.alloc(size_t(cfg_.hkv) * T * size_t(cfg_.hd) * 2, "mg_pck");
  pcv_ = g.alloc(size_t(cfg_.hkv) * T * size_t(cfg_.hd) * 2, "mg_pcv");
  pao_ = g.alloc(T * QD * 2, "mg_pao");
  po_ = g.alloc(T * D * 4, "mg_po");
  ph_ = g.alloc(T * I * 2, "mg_ph");
}

// ---- sequence, KV growth, checkpoints & SSD prefix cache ----

bool MuseGlimmer::ensure_rings(Seq& s) {
  Gpu& g = Gpu::get();
  const size_t rbytes = size_t(cfg_.hkv) * size_t(ring_rows_) * kv_row_bytes(cfg_.hd);
  size_t need = 0;
  for (int l = 0; l < cfg_.layers; ++l)
    if (cfg_.kind[size_t(l)] == 'S' && !s.kc[size_t(l)]) need += 2 * rbytes;
  if (need && mem_budget_ && g.allocated_bytes() + need > mem_budget_) return false;
  for (int l = 0; l < cfg_.layers; ++l) {
    if (cfg_.kind[size_t(l)] != 'S' || s.kc[size_t(l)]) continue;
    s.kc[size_t(l)] = g.alloc(rbytes, "mg_rk");
    s.vc[size_t(l)] = g.alloc(rbytes, "mg_rv");
  }
  return true;
}

std::unique_ptr<Seq> MuseGlimmer::new_seq(int limit, int initial) {
  auto s = std::make_unique<Seq>();
  s->limit = limit;
  s->kc.resize(size_t(cfg_.layers));
  s->vc.resize(size_t(cfg_.layers));
  s->tok = Gpu::get().alloc(size_t(limit + kMaxTreeRows + 64) * 4, "mg_tok");
  if (initial == 0) return s;
  if (!ensure_rings(*s)) fatal("MuseGlimmer: sliding-window rings exceed memory budget");
  const int cap = initial > 0 ? std::min(initial, limit) : std::min(1024, limit);
  if (cap > 0) grow_kv(*s, cap, kvgrow::kBatch);
  return s;
}

void MuseGlimmer::grow_kv(Seq& s, int cap, size_t batch) {
  Gpu& g = Gpu::get();
  const size_t row = kv_row_bytes(cfg_.hd);
  const size_t new_bytes = size_t(cfg_.hkv) * size_t(cap) * row;
  const uint32_t n16 = uint32_t(row / 16);
  std::vector<Buffer> drop;
  size_t in_batch = 0;
  auto enc = s.cap > 0 ? g.begin() : nullptr;
  auto flush = [&] {
    if (!enc || drop.empty()) return;
    enc->commit();
    enc->wait();
    for (Buffer& b : drop) g.release(b);
    drop.clear();
    in_batch = 0;
    enc = g.begin();
  };
  for (int l = 0; l < cfg_.layers; ++l) {
    if (cfg_.kind[size_t(l)] != 'F') continue;
    for (int kv = 0; kv < 2; ++kv) {
      Buffer& cur = kv ? s.vc[size_t(l)] : s.kc[size_t(l)];
      if (s.cap > 0 && in_batch > 0 && in_batch + new_bytes > batch) flush();
      Buffer nb = g.alloc(new_bytes, kv ? "mg_fv" : "mg_fk");
      if (s.cap > 0 && cur) {
        const uint32_t p[4] = {uint32_t(s.cap) * n16, uint32_t(s.cap) * n16, uint32_t(cap) * n16, 0};
        enc->use(pipe("kv_copy_prefix"));
        enc->buf(0, cur);
        enc->buf(1, nb);
        enc->bytes(2, p, sizeof p);
        enc->dispatch((p[0] + 255) / 256, uint32_t(cfg_.hkv), 1, 256);
        drop.push_back(cur);
        in_batch += new_bytes;
      }
      cur = nb;
    }
  }
  if (enc && !drop.empty()) {
    enc->commit();
    enc->wait();
    for (Buffer& b : drop) g.release(b);
  }
  s.cap = cap;
}

bool MuseGlimmer::reserve(Seq& s, int need) {
  if (!ensure_rings(s)) return false;
  if (need <= s.cap) return true;
  if (need > s.limit) return false;
  const size_t per = kv_per_pos(cfg_);
  const size_t unit = size_t(cfg_.hkv) * kv_row_bytes(cfg_.hd);
  const size_t alloc = Gpu::get().allocated_bytes();
  const size_t room = mem_budget_ ? (mem_budget_ > alloc ? mem_budget_ - alloc : 0) : SIZE_MAX;
  const kvgrow::Plan pl = kvgrow::plan(s.cap, need, s.limit, per, unit, room);
  if (!pl.target) return false;
  grow_kv(s, pl.target, pl.batch);
  return true;
}

void MuseGlimmer::drop_kv(Seq& s) {
  Gpu& g = Gpu::get();
  for (Buffer& b : s.kc) g.release(b);
  for (Buffer& b : s.vc) g.release(b);
  s.cap = 0;
}

void MuseGlimmer::reset(Seq& s) { (void)s; }

bool MuseGlimmer::copy_prefix(Encoder& e, const Seq& src, Seq& dst, int n) {
  if (n <= 0 || n > src.cap || n > dst.cap) return false;
  const uint32_t n16 = uint32_t(kv_row_bytes(cfg_.hd) / 16);
  const uint32_t p[4] = {uint32_t(n) * n16, uint32_t(src.cap) * n16, uint32_t(dst.cap) * n16, 0};
  for (int l = 0; l < cfg_.layers; ++l) {
    if (cfg_.kind[size_t(l)] != 'F') continue;
    for (int kv = 0; kv < 2; ++kv) {
      e.use(pipe("kv_copy_prefix"));
      e.buf(0, kv ? src.vc[size_t(l)] : src.kc[size_t(l)]);
      e.buf(1, kv ? dst.vc[size_t(l)] : dst.kc[size_t(l)]);
      e.bytes(2, p, sizeof p);
      e.dispatch((p[0] + 255) / 256, uint32_t(cfg_.hkv), 1, 256);
    }
  }
  return true;
}

Checkpoint MuseGlimmer::new_checkpoint() {
  Gpu& g = Gpu::get();
  Checkpoint c;
  c.rec.resize(size_t(cfg_.layers) * 2);
  const size_t rbytes = size_t(cfg_.hkv) * size_t(ring_rows_) * kv_row_bytes(cfg_.hd);
  for (int l = 0; l < cfg_.layers; ++l) {
    if (cfg_.kind[size_t(l)] != 'S') continue;
    c.rec[size_t(2 * l)] = g.alloc(rbytes, "mg_ck_k");
    c.rec[size_t(2 * l + 1)] = g.alloc(rbytes, "mg_ck_v");
  }
  return c;
}

void MuseGlimmer::save(Encoder& e, const Seq& s, Checkpoint& c, int pos) {
  for (int l = 0; l < cfg_.layers; ++l) {
    if (cfg_.kind[size_t(l)] != 'S') continue;
    for (int kv = 0; kv < 2; ++kv) {
      const Buffer& src = kv ? s.vc[size_t(l)] : s.kc[size_t(l)];
      const Buffer& dst = c.rec[size_t(2 * l + kv)];
      if (!src || !dst) continue;
      const uint32_t words = uint32_t(std::min(src.size, dst.size) / 16);
      e.use(pipe("copy_u32"));
      e.buf(0, src); e.buf(1, dst); e.val(2, words);
      e.dispatch((words + 255) / 256, 1, 1, 256);
    }
  }
  c.pos = pos;
}

void MuseGlimmer::restore(Encoder& e, Seq& s, const Checkpoint& c) {
  for (int l = 0; l < cfg_.layers; ++l) {
    if (cfg_.kind[size_t(l)] != 'S') continue;
    for (int kv = 0; kv < 2; ++kv) {
      const Buffer& src = c.rec[size_t(2 * l + kv)];
      const Buffer& dst = kv ? s.vc[size_t(l)] : s.kc[size_t(l)];
      if (!src || !dst) continue;
      const uint32_t words = uint32_t(std::min(src.size, dst.size) / 16);
      e.use(pipe("copy_u32"));
      e.buf(0, src); e.buf(1, dst); e.val(2, words);
      e.dispatch((words + 255) / 256, 1, 1, 256);
    }
  }
}

std::string MuseGlimmer::disk_format() const {
  char b[256];
  snprintf(b, sizeof b, "muse_glimmer %s; K, V %s [%d][cap][%d]%s; rings of %d; %s",
           std::string(cfg_.kind.begin(), cfg_.kind.end()).c_str(), kv_i8() ? "i8" : "f16", cfg_.hkv,
           int(kv_row_bytes(cfg_.hd)), kv_i8() ? " (int8)" : "", ring_rows_, formats_summary().c_str());
  return b;
}

void MuseGlimmer::disk_rows(const Seq& s, bool mtp, std::vector<KvRows>& out) const {
  (void)mtp;
  for (int l = 0; l < cfg_.layers; ++l)
    if (cfg_.kind[size_t(l)] == 'F')
      for (const Buffer* b : {&s.kc[size_t(l)], &s.vc[size_t(l)]})
        out.push_back({*b, cfg_.hkv, kv_row_bytes(cfg_.hd)});
}

void MuseGlimmer::disk_state(const Seq& s, const Checkpoint* ck, std::vector<Buffer>& out) const {
  for (int l = 0; l < cfg_.layers; ++l)
    if (cfg_.kind[size_t(l)] == 'S')
      for (size_t kv = 0; kv < 2; ++kv)
        out.push_back(!ck ? (kv ? s.vc[size_t(l)] : s.kc[size_t(l)])
                          : 2 * size_t(l) + kv < ck->rec.size() ? ck->rec[2 * size_t(l) + kv] : Buffer{});
}

}  // namespace ni
