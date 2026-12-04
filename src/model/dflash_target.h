// Shared types and target contract for DFlash / DFlash2 block-diffusion speculative decoding.
// Any model backend (Qwen35, MuseGlimmer, ...) that implements DFlashTarget can pair with DFlash2 and KFlash
// without coupling DFlash2 to one architecture's class.
#pragma once

#include "loader/safetensors.h"
#include "metal/gpu.h"
#include "model/dflash_config.h"
#include "model/model.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ni {

// A linear layer's weights. Formats (src/kernels/wfmt.metal): MLX affine `bits`-bit codes (2-8; uint32 words, a
// little-endian bit stream along each row) with bf16 scale and bias per group of `gs` inputs, or bits = 16: bf16
// weights [N, K] with no scales / biases (s and b then point at w, so buffer bindings stay valid; no kernel
// reads them). Routed experts may also be ggml's Q2_0 (q20; src/model/moe_q20.h) or EXL3 trellises (exl3).
struct QLinear {
  const Tensor* w = nullptr;
  const Tensor* s = nullptr;
  const Tensor* b = nullptr;
  uint32_t N = 0, K = 0;
  int bits = 4, gs = 64;
  bool q20 = false;   // Q2_0 (bits 2, gs 64): routed experts of Qwen3.8-Flash-Next only
  bool exl3 = false;  // EXL3 trellis (routed experts of Qwen3.8-Flash-Next, the EXL3 packs): xn halfwords a 16 x 16 tile
  uint32_t xn = 0;
  bool mtp = false;   // part of the MTP head (8-bit prefill GEMM on qmr8 since it was introduced)
  bool gate = false;  // the trunk's MoE router / shared-expert gate: their 8-bit prefill GEMMs keep the old kernels
  // Routed experts of a GGUF import kept in llama.cpp's blocks (src/kernels/wfmt_iq.metal): their GGUF type
  // (gguf::iq_gpu_type's; bits 1-3, gs 256, s and b point at w), 0 otherwise.
  uint32_t iq = 0;
  uint32_t iq_x1 = 0, iq_x2 = 0, iq_x3 = 0, iq_d = 0;
  explicit operator bool() const { return w != nullptr; }
  bool dense() const { return bits == 16 && !iq; }
  bool q4() const { return bits == 4 && gs == 64 && !iq; }  // the specialized 4-bit kernels
  bool q8() const { return bits == 8 && gs == 64 && !iq; }  // the specialized 8-bit kernels
  std::string fmt() const;
  std::string name() const;
  bool same_format(const QLinear& o) const {
    return iq == o.iq && q20 == o.q20 && exl3 == o.exl3 && bits == o.bits && (bits == 16 || exl3 || gs == o.gs);
  }
  size_t row_bytes() const;
  size_t group_row_bytes() const { return bits == 16 || iq ? 0 : size_t(K / gs) * 2; }
};

// Target hidden capture for a block drafter (DFlash2):
// after target layer l (mixer + FFN residual add), every row whose position p lies in
// [pos_base, pos_base + rows) is copied (fp32 -> bf16) to dst row p - pos_base, columns
// [slot[l] * H, (slot[l] + 1) * H). Unset (the default) adds no work anywhere.
struct CaptureHook {
  Buffer dst;              // bf16 [rows, ld]
  uint32_t ld = 0;         // elements per dst row (slots * H)
  int pos_base = 0, rows = 0;
  std::vector<int> slot;   // per target layer: capture slot, or -1
};

// Optional pre-packed 4-bit coefficient image for 8-row verify GEMMs (verify8_packed_coeff.metal).
struct PackedCoeffBuffers {
  Buffer payload, headers;
  uint32_t ks = 0, rg = 0;
  explicit operator bool() const { return bool(payload) && bool(headers); }
};

// One output segment of a multi-segment 8-row verify GEMM (qmm8 / qmm8t / qmm8g).
struct V8Seg {
  const QLinear* L = nullptr;
  Buffer y;
  uint32_t y_ld = 0;  // 0: N
  bool add = false;   // y += X W^T
  PackedCoeffBuffers packed;
};

class DFlashTarget {
 public:
  virtual ~DFlashTarget() = default;

  virtual DFlashTargetConfig dflash_config() const = 0;
  virtual const std::string& model_dir() const = 0;
  virtual const QLinear& embed_table() const = 0;
  virtual const QLinear& lm_head() const = 0;

  virtual bool block_drafter_ok() const { return true; }
  virtual bool verify_tree_ok() const = 0;
  virtual bool verify_wide_ok() const = 0;
  virtual uint32_t dflash_dense_rows() const = 0;
  virtual bool dflash_lanes_default() const { return false; }
  virtual bool dflash_v8_gemm_ok() const { return false; }

  virtual void set_capture(const CaptureHook* h) = 0;
  virtual void set_verify_tree(const Buffer* tree) = 0;
  virtual void set_verify_row_limit(const Buffer* rows) = 0;
  virtual void set_verify_moe_exact(bool on) = 0;
  virtual void set_tree_rows(int rows, bool drafting = false) = 0;

  virtual void encode_verify(Encoder& e, Seq& s, int pos, int R, const SamplingParams& sp, uint32_t step,
                             bool v8 = false) = 0;
  virtual void encode_kv_tree_compact(Encoder& e, Seq& s, int pos, const Buffer& tree) = 0;
  virtual Buffer verify_cand_vals() const = 0;
  virtual Buffer verify_cand_ids() const = 0;
  virtual Buffer verify_samples() const = 0;
  virtual uint32_t verify_candidates(const SamplingParams& sp) const = 0;

  // Target-side 8-row verify GEMMs reused by DFlash2 when dflash_v8_gemm_ok() is true.
  virtual void encode_dflash_qmm8(Encoder& e, const std::vector<V8Seg>& segs, int R, const Buffer& table,
                                  const Buffer& sums) {
    (void)e, (void)segs, (void)R, (void)table, (void)sums;
  }
  virtual bool encode_dflash_gu8(Encoder& e, const QLinear& gate, const QLinear& up, const Buffer& table,
                                 const Buffer& sums, const Buffer& h, const Buffer& hs, int R,
                                 const PackedCoeffBuffers& gate_packed, const PackedCoeffBuffers& up_packed) {
    (void)e, (void)gate, (void)up, (void)table, (void)sums, (void)h, (void)hs, (void)R, (void)gate_packed,
        (void)up_packed;
    return false;
  }

  // Per-sequence recurrent commit/flush hooks for Engine's DFlash decode loop (no-op for attention-only models).
  virtual void commit_rows(Seq& s, int n) { (void)s, (void)n; }
  virtual void encode_flush(Encoder& e, Seq& s) { (void)e, (void)s; }
};

}  // namespace ni
