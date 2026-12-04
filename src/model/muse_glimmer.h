// Muse Glimmer (model_type "muse_glimmer" / "muse_glimmer_text"): 30B dense decoder-only transformer
// (52 layers, hidden 6656, intermediate 19968, 32 Q / 2 KV heads x 128, 3:1 sliding-window 2048 RoPE and
// full-attention NoPE, scaleless embed and Q/K RMSNorm, pre+post sublayer RMSNorms, per-head sigmoid attention
// output gate, output_multiplier + tanh logit softcapping).
// Supports BF16 and MLX affine-quantized checkpoints (including mixed per-module bit widths), fp16 and NI_KV_I8
// KV caches, SSD prefix cache, and DFlash + KFlash tree speculative decoding via DFlashTarget.
#pragma once

#include "loader/safetensors.h"
#include "model/dflash_target.h"
#include "model/model.h"
#include "model/muse_glimmer_config.h"

#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace ni {

struct MuseGlimmerLayer {
  char kind = 'S';          // 'S' sliding window, 'F' full attention
  double rope_theta = 0.0;  // >0: NeoX RoPE with this base; 0: NoPE
  const Tensor* in_norm = nullptr;
  const Tensor* post_attn_norm = nullptr;
  const Tensor* pre_ffn_norm = nullptr;
  const Tensor* post_ffn_norm = nullptr;
  QLinear q, k, v, gate, o;
  QLinear mg, mu, md;
};

class MuseGlimmer : public Model, public DFlashTarget {
 public:
  static constexpr int kMaxVerify = 8;
  static constexpr int kMaxTreeRows = 32;

  explicit MuseGlimmer(const std::string& path, int prefill_chunk = 2048);
  ~MuseGlimmer() override;

  static bool is_model(const std::string& dir);
  static MuseGlimmerConfig read_config(const std::string& dir);
  static MemPlan plan(const std::string& path, int prefill_chunk = 2048);
  static size_t kv_per_pos(const MuseGlimmerConfig& c);
  static size_t ring_bytes(const MuseGlimmerConfig& c);
  static uint32_t kf_dense_rows();

  const MuseGlimmerConfig& config() const { return cfg_; }
  int vocab() const override { return cfg_.vocab; }
  const std::vector<int>& eos_ids() const override { return cfg_.eos; }
  std::string formats_summary() const;

  // ---- Model ----
  void set_mem_budget(size_t bytes) override { mem_budget_ = bytes; }
  std::unique_ptr<Seq> new_seq(int limit, int initial = -1) override;
  bool reserve(Seq& s, int need) override;
  void drop_kv(Seq& s) override;
  size_t kv_bytes_per_pos() const override { return kv_per_pos(cfg_); }
  void reset(Seq& s) override;
  bool copy_prefix(Encoder& e, const Seq& src, Seq& dst, int n) override;
  Checkpoint new_checkpoint() override;
  void save(Encoder& e, const Seq& s, Checkpoint& c, int pos) override;
  void restore(Encoder& e, Seq& s, const Checkpoint& c) override;
  void encode_step(Encoder& e, Seq& s, int pos, const SamplingParams& sp, uint32_t step, bool sample = true) override;
  void encode_prefill(Encoder& e, Seq& s, int pos0, int T, const SamplingParams& sp, uint32_t step, bool sample,
                      Checkpoint* snap = nullptr, int snap_row = 0) override;
  int prefill_chunk() const override { return tmax_; }
  bool can_snapshot() const override { return false; }
  std::string disk_format() const override;
  void disk_rows(const Seq& s, bool mtp, std::vector<KvRows>& out) const override;
  void disk_state(const Seq& s, const Checkpoint* c, std::vector<Buffer>& out) const override;

  // ---- DFlashTarget ----
  DFlashTargetConfig dflash_config() const override { return muse_glimmer_dflash_config(cfg_, kf_dense_rows()); }
  const std::string& model_dir() const override { return path_; }
  const QLinear& embed_table() const override { return embed_; }
  const QLinear& lm_head() const override { return head_; }
  bool block_drafter_ok() const override { return true; }
  bool verify_tree_ok() const override { return true; }
  bool verify_wide_ok() const override { return cfg_.hidden % 256 == 0 && cfg_.intermediate % 256 == 0; }
  uint32_t dflash_dense_rows() const override { return kf_dense_rows(); }
  bool dflash_lanes_default() const override { return false; }
  bool dflash_v8_gemm_ok() const override { return true; }
  void set_capture(const CaptureHook* h) override { cap_ = h; }
  void set_verify_tree(const Buffer* tree) override { v8_tree_ = tree; }
  void set_verify_row_limit(const Buffer* rows) override { (void)rows; }
  void set_verify_moe_exact(bool on) override { (void)on; }
  void set_tree_rows(int rows, bool drafting = false) override;
  void encode_verify(Encoder& e, Seq& s, int pos, int R, const SamplingParams& sp, uint32_t step,
                     bool v8 = false) override;
  void encode_kv_tree_compact(Encoder& e, Seq& s, int pos, const Buffer& tree) override;
  Buffer verify_cand_vals() const override { return cand_v_; }
  Buffer verify_cand_ids() const override { return cand_i_; }
  Buffer verify_samples() const override { return samp_; }
  uint32_t verify_candidates(const SamplingParams& sp) const override;
  void encode_dflash_qmm8(Encoder& e, const std::vector<V8Seg>& segs, int R, const Buffer& table,
                          const Buffer& sums) override;
  bool encode_dflash_gu8(Encoder& e, const QLinear& gate, const QLinear& up, const Buffer& table, const Buffer& sums,
                         const Buffer& h, const Buffer& hs, int R, const PackedCoeffBuffers& gp,
                         const PackedCoeffBuffers& up_p) override;

  // ---- tools (logit_dump, muse_glimmer_check) ----
  float* logits() { return logits_.as<float>(); }
  void encode_logits_rows(Encoder& e, Seq& s, int pos0, int T, const Buffer& out);

 private:
  static Pipeline pipe(const std::string& n);
  void load(int prefill_chunk);
  void alloc_buffers();
  void alloc_prefill();
  bool ensure_rings(Seq& s);
  void grow_kv(Seq& s, int cap, size_t batch);
  int cache_rows(const Seq& s, int layer) const { return cfg_.kind[size_t(layer)] == 'S' ? ring_rows_ : s.cap; }
  const Tensor* bf16_copy(const Tensor* t, float offset);
  QLinear load_linear(const std::string& base, const std::string& canonical);
  const float* rope_cs(double theta, int pos);
  const Buffer& rope_inv_buf(double theta);

  // Decode (R = 1) encoders
  void enc_embed(Encoder& e, const Buffer& tokens, int tok_off, int R, const Buffer& out);
  void enc_rms_norm_inplace(Encoder& e, const Buffer& x, int R, float eps);
  void enc_post_norm_add(Encoder& e, const Buffer& h, const Buffer& y, const Tensor* post_w, int R,
                         const Tensor* next_w = nullptr, const Buffer* xh = nullptr);
  void enc_logit_post(Encoder& e, const Buffer& logits, int R);
  void enc_mv(Encoder& e, const std::vector<V8Seg>& segs, const Buffer& x, const Tensor* norm);
  void enc_mv_gu(Encoder& e, const QLinear& g, const QLinear& u, const Buffer& x, const Tensor* norm, const Buffer& out);
  void enc_layer_decode(Encoder& e, Seq& s, int li, int pos, const Buffer* x_override = nullptr);

  // Verify / tree verify (R = 2..tree_rows_) encoders
  bool enc_x8(Encoder& e, const Buffer& x, int R, int K, const Tensor* norm, bool tw);
  void enc_qmm8(Encoder& e, const std::vector<V8Seg>& segs, int R, const Buffer& table, const Buffer& sums,
                const Buffer* tt = nullptr);
  void enc_swiglu_x8(Encoder& e, const Buffer& g, const Buffer& u, int R, bool write_t);
  void enc_layer_verify(Encoder& e, Seq& s, int li, int pos, int R);
  void enc_capture(Encoder& e, int li, const Buffer& h, int pos0, int R);

  // Prefill (T > 1) encoders
  void enc_rows_half(Encoder& e, const Buffer& x, const Tensor* norm, const Buffer& y, int T);
  void enc_gemm(Encoder& e, const QLinear& W, const Buffer& xh, const Buffer& y, int M, bool add = false);
  void enc_gemm_gu(Encoder& e, const QLinear& G, const QLinear& U, const Buffer& xh, const Buffer& h, int M);
  void enc_layer_prefill(Encoder& e, Seq& s, int li, int pos0, int T, bool last_layer);
  void enc_prefill_rows(Encoder& e, Seq& s, int pos0, int T, bool last_row_only = false, bool need_last = true);

  // Sampling
  void enc_sample(Encoder& e, const Buffer& lrow, const Buffer& tokens, int out_index, const SamplingParams& sp,
                  uint32_t step);

  std::string path_;
  MuseGlimmerConfig cfg_;
  WeightStore ws_;
  std::string model_prefix_;  // "model.language_model.", "language_model.model.", or "model."
  std::string head_prefix_;   // "", "language_model."
  bool zero_centred_norms_ = false;
  int ring_rows_ = 0, tmax_ = 0, tree_rows_ = kMaxVerify;
  bool split_merges_ = false, qmt_ = false, need_wfmt_ = false;
  size_t mem_budget_ = 0;

  QLinear embed_, head_;
  const Tensor* final_norm_ = nullptr;
  std::vector<MuseGlimmerLayer> layers_;
  std::deque<Tensor> owned_;
  std::vector<Buffer> owned_bufs_;
  std::map<double, Buffer> inv_freqs_;
  std::vector<float> cs_scratch_;

  // Decode + verify activations (sized for tree_rows_ rows)
  Buffer x_, q_, k_, v_, gate_, ao_, mh_, mu_, logits_;
  Buffer v8t_, v8s_, v8tt_, v8tl_, v8sl_;  // X8 & T tables for verify GEMMs
  Buffer part_o_, part_ml_, acnt_;
  Buffer cand_v_, cand_i_, samp_, sprob_;

  // Prefill activations (allocated on first prefill chunk > kMaxVerify)
  Buffer px_, pxh_, pq_, pk_, pv_, pgate_, pck_, pcv_, pao_, po_, ph_, phg_, phu_;

  // DFlash hooks
  const CaptureHook* cap_ = nullptr;
  const Buffer* v8_tree_ = nullptr;
};

}  // namespace ni
