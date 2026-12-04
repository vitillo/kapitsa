// Pure-C++ config parsing and memory-geometry helpers for Muse Glimmer (no Metal headers, so CPU tests link directly).
#pragma once

#include "model/dflash_config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace ni {

struct MuseGlimmerConfig {
  int hidden = 0, intermediate = 0, vocab = 0, layers = 0;
  int hq = 0, hkv = 0, hd = 128;
  int window = 2048;        // sliding window size (keys visible, including current row)
  int max_pos = 131072;
  float eps = 1e-5f;        // rms_norm_eps (embedding, pre-attn, pre-ffn, QK, final norm)
  float post_eps = 1e-8f;   // post_norm_eps (post-attn, post-ffn residual norms)
  float qk_scale = 3.87f;   // attention score multiplier (instead of 1/sqrt(head_dim))
  float output_mult = 1.0f; // logit pre-softcap multiplier (output_multiplier)
  float logit_cap = 0.0f;   // final_logit_softcapping (<= 0 disables softcap)
  bool tie_embeddings = false;
  int bos = -1;
  std::vector<int> eos;
  std::vector<char> kind;   // per layer: 'S' sliding-window, 'F' full attention
  std::vector<double> rope_theta;  // per layer: >0 enables RoPE, 0 disables RoPE (NoPE)
  int default_bits = 16, default_gs = 64;  // default quantization from config.json (16 = bf16)
  std::map<std::string, std::pair<int, int>> mod_quant;  // per-module (bits, group_size) overrides
  // Default sampling from generation_config.json (when present)
  float default_temp = 1.0f, default_top_p = 0.95f;
  int default_top_k = 64;
};

// Sliding-window ring buffer rows: window + 32 spare rows (accommodates up to 32-row wide tree verifies) rounded up to 8.
inline int muse_glimmer_ring_rows(int window) {
  return window > 0 ? ((window + 32 + 7) / 8 * 8) : 0;
}

inline bool is_muse_glimmer_config(const nlohmann::json& root) {
  if (!root.is_object()) return false;
  const std::string mt = root.value("model_type", std::string());
  if (mt == "muse_glimmer" || mt == "muse_glimmer_text") return true;
  if (root.contains("text_config") && root["text_config"].is_object()) {
    const std::string tmt = root["text_config"].value("model_type", std::string());
    if (tmt == "muse_glimmer_text" || tmt == "muse_glimmer") return true;
  }
  return false;
}

// Parses config.json (and optional generation_config.json). Returns empty string on success, else an error message.
inline std::string parse_muse_glimmer_config(const nlohmann::json& root, const nlohmann::json& gen,
                                             MuseGlimmerConfig& out) {
  if (!is_muse_glimmer_config(root)) return "not a muse_glimmer config";
  const nlohmann::json& tc =
      (root.contains("text_config") && root["text_config"].is_object()) ? root["text_config"] : root;

  MuseGlimmerConfig c;
  c.hidden = tc.value("hidden_size", 0);
  c.intermediate = tc.value("intermediate_size", 0);
  c.vocab = tc.value("vocab_size", 0);
  c.layers = tc.value("num_hidden_layers", 0);
  c.hq = tc.value("num_attention_heads", 0);
  c.hkv = tc.value("num_key_value_heads", 0);
  c.hd = tc.value("head_dim", c.hq > 0 ? c.hidden / c.hq : 128);
  c.window = tc.value("sliding_window", 2048);
  c.max_pos = tc.value("max_position_embeddings", 131072);
  c.eps = tc.value("rms_norm_eps", 1e-5f);
  c.post_eps = tc.value("post_norm_eps", 1e-8f);
  c.qk_scale = tc.value("qk_scale_factor", 1.0f / std::sqrt(float(std::max(1, c.hd))));
  c.output_mult = tc.value("output_multiplier", 1.0f);
  if (tc.contains("final_logit_softcapping") && tc["final_logit_softcapping"].is_number())
    c.logit_cap = tc["final_logit_softcapping"].get<float>();
  c.tie_embeddings = tc.value("tie_word_embeddings", root.value("tie_word_embeddings", false));
  c.bos = tc.value("bos_token_id", root.value("bos_token_id", -1));

  auto add_eos = [&](const nlohmann::json& j) {
    if (!j.is_object() || !j.contains("eos_token_id")) return;
    const auto& e = j["eos_token_id"];
    auto push = [&](int id) {
      if (id >= 0 && std::find(c.eos.begin(), c.eos.end(), id) == c.eos.end()) c.eos.push_back(id);
    };
    if (e.is_number_integer()) push(e.get<int>());
    else if (e.is_array())
      for (const auto& v : e)
        if (v.is_number_integer()) push(v.get<int>());
  };
  add_eos(tc);
  add_eos(root);
  add_eos(gen);
  if (gen.is_object()) {
    if (gen.contains("temperature") && gen["temperature"].is_number()) c.default_temp = gen["temperature"].get<float>();
    if (gen.contains("top_p") && gen["top_p"].is_number()) c.default_top_p = gen["top_p"].get<float>();
    if (gen.contains("top_k") && gen["top_k"].is_number_integer()) c.default_top_k = gen["top_k"].get<int>();
  }

  if (c.layers <= 0 || c.hidden <= 0 || c.intermediate <= 0 || c.vocab <= 0 || c.hq <= 0 || c.hkv <= 0)
    return "missing or non-positive Muse Glimmer dimensions";
  if (c.hd != 128) return "Muse Glimmer requires head_dim == 128 (got " + std::to_string(c.hd) + ")";
  if (c.hq % c.hkv != 0 || c.hq / c.hkv != 16)
    return "Muse Glimmer kernels require GQA 16:1 (got " + std::to_string(c.hq) + "/" + std::to_string(c.hkv) + ")";
  if (c.hidden % 64 != 0 || c.intermediate % 64 != 0)
    return "Muse Glimmer requires hidden_size and intermediate_size multiples of 64";

  c.kind.assign(size_t(c.layers), 'S');
  if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
    if (tc["layer_types"].size() != size_t(c.layers)) return "layer_types length != num_hidden_layers";
    for (int i = 0; i < c.layers; ++i) {
      const std::string lt = tc["layer_types"][size_t(i)].get<std::string>();
      if (lt == "sliding_attention") c.kind[size_t(i)] = 'S';
      else if (lt == "full_attention") c.kind[size_t(i)] = 'F';
      else return "unsupported Muse Glimmer layer_type: " + lt;
    }
  } else {
    for (int i = 0; i < c.layers; ++i) c.kind[size_t(i)] = ((i + 1) % 4 == 0) ? 'F' : 'S';
  }

  const double default_theta = tc.value("rope_theta", 500000.0);
  c.rope_theta.assign(size_t(c.layers), 0.0);
  if (tc.contains("layer_rope_theta") && tc["layer_rope_theta"].is_array()) {
    if (tc["layer_rope_theta"].size() != size_t(c.layers)) return "layer_rope_theta length != num_hidden_layers";
    for (int i = 0; i < c.layers; ++i) c.rope_theta[size_t(i)] = tc["layer_rope_theta"][size_t(i)].get<double>();
  } else {
    for (int i = 0; i < c.layers; ++i) c.rope_theta[size_t(i)] = (c.kind[size_t(i)] == 'S') ? default_theta : 0.0;
  }

  // Quantization config (MLX packs put it at root["quantization"] or root["quantization_config"]).
  auto read_quant = [&](const nlohmann::json& q) {
    if (!q.is_object()) return;
    if (q.contains("bits") && q["bits"].is_number_integer()) c.default_bits = q["bits"].get<int>();
    if (q.contains("group_size") && q["group_size"].is_number_integer()) c.default_gs = q["group_size"].get<int>();
    for (auto& [k, v] : q.items()) {
      if (v.is_object() && v.contains("bits")) {
        c.mod_quant[k] = {v.value("bits", c.default_bits), v.value("group_size", c.default_gs)};
      }
    }
  };
  if (root.contains("quantization")) read_quant(root["quantization"]);
  else if (root.contains("quantization_config")) read_quant(root["quantization_config"]);

  out = std::move(c);
  return "";
}

inline DFlashTargetConfig muse_glimmer_dflash_config(const MuseGlimmerConfig& c, uint32_t wide_rows = (1u << 7)) {
  DFlashTargetConfig t;
  t.hidden = c.hidden;
  t.layers = c.layers;
  t.vocab = c.vocab;
  t.moe = false;
  t.dense_I = c.intermediate;
  t.hc = 1;
  t.group_size = c.default_gs;
  t.eos = c.eos;
  t.packed_coeff_ok = false;
  t.wide_rows = wide_rows;
  return t;
}

}  // namespace ni
