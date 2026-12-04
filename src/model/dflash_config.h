// Pure-C++ config validation for DFlash / DFlash2 / Muse Glimmer assistant drafters (no Metal headers, so CPU tests
// include it directly).
#pragma once

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace ni {

struct DFlashTargetConfig {
  int hidden = 0, layers = 0, vocab = 0;
  bool moe = false;
  int dense_I = 0, hc = 1, group_size = 64;
  int experts = 0, top_k = 0, moe_I = 0, shared_I = 0;
  std::vector<int> eos;
  // Optional recurrent-layer geometry for plan_bytes() wide-tape sizing (0 for attention-only models).
  int linear_layers = 0, lin_hk = 0, lin_hv = 0, lin_dk = 0, lin_dv = 0;
  bool packed_coeff_ok = false;
  uint32_t wide_rows = 0;  // allowed verify row bitmask (bit n-1 for n rows); 0 means single 8-row tile
};

inline bool dflash_is_muse_assistant(const nlohmann::json& c) {
  if (!c.is_object()) return false;
  if (c.value("model_type", std::string()) == "muse_glimmer_assistant") return true;
  return c.value("architectures", nlohmann::json::array()) == nlohmann::json::array({"MuseGlimmerAssistantModel"});
}

inline bool dflash_is_v1(const nlohmann::json& c) {
  if (!c.is_object()) return false;
  if (dflash_is_muse_assistant(c)) return true;
  return c.value("architectures", nlohmann::json::array()) == nlohmann::json::array({"DFlashDraftModel"});
}

inline std::string dflash_target_reduction(const DFlashTargetConfig& t) {
  return t.hc > 1 ? "stream_mean" : "none";
}

// Load-time geometry checks of a drafter config.json against a target (returns empty vector if supported).
inline std::vector<std::string> dflash_config_problems(const nlohmann::json& c, const DFlashTargetConfig& t,
                                                       int min_block = 8, int min_win = 2048, int rank = 256,
                                                       int topk = 16) {
  std::vector<std::string> bad;
  if (!c.is_object()) return {"config.json is not a JSON object"};
  auto check = [&](bool ok, const char* what) {
    if (!ok) bad.push_back(what);
  };
  const nlohmann::json dc = c.contains("dflash_config") && c["dflash_config"].is_object()
                                ? c["dflash_config"]
                                : nlohmann::json::object();
  {
    const std::string want = dflash_target_reduction(t);
    if (dc.contains("target_hidden_reduction") &&
        !(dc["target_hidden_reduction"].is_string() && dc["target_hidden_reduction"].get<std::string>() == want))
      bad.push_back("target_hidden_reduction " + want + " (the target's)");
  }

  auto read_rope = [&](double& theta, std::string& rope_type) {
    theta = 0.0;
    rope_type = "default";
    if (c.contains("rope_parameters") && c["rope_parameters"].is_object()) {
      theta = c["rope_parameters"].value("rope_theta", 0.0);
      rope_type = c["rope_parameters"].value("rope_type", std::string("default"));
    } else {
      theta = c.value("rope_theta", 0.0);
    }
  };

  if (dflash_is_muse_assistant(c)) {
    const int NL = c.value("num_hidden_layers", 0), H = c.value("hidden_size", 0), I = c.value("intermediate_size", 0);
    const int vocab = c.value("vocab_size", t.vocab);
    const int nq = c.value("num_attention_heads", 0), nkv = c.value("num_key_value_heads", 0);
    const int hd = c.value("head_dim", nq ? H / nq : 0);
    const int window = c.value("sliding_window", 0);
    const int mask = c.value("mask_token_id", -1);
    const float eps = c.value("rms_norm_eps", 1e-5f);
    double theta = 0;
    std::string rope_type;
    read_rope(theta, rope_type);
    bool types = NL > 0 && (!c.contains("layer_types") || c["layer_types"].size() == size_t(NL));
    bool any_sliding = false;
    if (types && c.contains("layer_types")) {
      for (const auto& lt : c["layer_types"]) {
        types = types && (lt == "sliding_attention" || lt == "full_attention");
        if (lt == "sliding_attention") any_sliding = true;
      }
    }
    check(types, "layer types sliding / full attention");
    check(!any_sliding || window >= min_win, "sliding window >= 2048");
    check(c.value("block_size", min_block) >= min_block, "block >= 8");
    check(theta > 0 && rope_type == "default", "default rope");
    check(nq == 32 && nkv == 8 && hd == 128, "heads 32/8 x 128");
    check(eps > 0.0f && eps <= 1e-4f, "eps in (0, 1e-4]");
    check(H == t.hidden, "draft hidden == target hidden");
    check(vocab == t.vocab && vocab > 0, "vocab == target vocab");
    bool in_range = c.contains("target_layer_ids") && c["target_layer_ids"].is_array() && !c["target_layer_ids"].empty();
    if (in_range)
      for (const auto& v : c["target_layer_ids"])
        in_range = in_range && v.is_number_integer() && v.get<int>() >= 0 && v.get<int>() < t.layers;
    check(in_range, "target_layer_ids in range");
    check(H % 64 == 0 && I % 64 == 0, "hidden/intermediate multiples of 64");
    check(mask >= 0 && mask < vocab, "mask id");
    return bad;
  }

  if (!c.contains("dflash_config")) return {"dflash_config"};

  if (c.value("architectures", nlohmann::json::array()) == nlohmann::json::array({"DFlashDraftModel"})) {
    const int NL = c.value("num_hidden_layers", 0), H = c.value("hidden_size", 0), I = c.value("intermediate_size", 0);
    const int vocab = c.value("vocab_size", 0), nq = c.value("num_attention_heads", 0),
              nkv = c.value("num_key_value_heads", 0), hd = c.value("head_dim", nq ? H / nq : 0);
    const int mask = dc.value("mask_token_id", -1);
    double theta = 0;
    std::string rope_type;
    read_rope(theta, rope_type);
    check(c.contains("dflash_config"), "dflash_config");
    check(!(dc.contains("causal") && dc["causal"] == true) && !(c.contains("is_causal") && c["is_causal"] == true),
          "non-causal block");
    bool types = NL > 0 && (!c.contains("layer_types") || c["layer_types"].size() == size_t(NL));
    if (types && c.contains("layer_types"))
      for (const auto& lt : c["layer_types"]) types = types && (lt == "sliding_attention" || lt == "full_attention");
    check(types, "layer types sliding / full attention");
    check(dc.value("block_size", min_block) >= min_block, "block >= 8");
    check(theta > 0 && rope_type == "default", "default rope");
    check(nq == 32 && nkv == 8 && hd == 128, "heads 32/8 x 128");
    check(c.value("rms_norm_eps", 1e-6f) == 1e-6f, "eps 1e-6");
    check(c.value("final_logit_softcapping", nlohmann::json()).is_null() && !dc.value("attention_sink_bias", false),
          "no softcap, no attention sinks");
    check(H == t.hidden, "draft hidden == target hidden");
    check(vocab == t.vocab, "vocab == target vocab");
    bool in_range = dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array() && !dc["target_layer_ids"].empty();
    if (in_range)
      for (const auto& v : dc["target_layer_ids"])
        in_range = in_range && v.is_number_integer() && v.get<int>() >= 0 && v.get<int>() < t.layers;
    check(in_range, "target_layer_ids in range");
    check(H % 64 == 0 && I % 64 == 0, "hidden/intermediate multiples of 64");
    check(mask >= 0 && mask < vocab, "mask id");
    return bad;
  }

  const int NL = c.value("num_hidden_layers", 0), H = c.value("hidden_size", 0), I = c.value("intermediate_size", 0);
  const int vocab = c.value("vocab_size", 0), nq = c.value("num_attention_heads", 0),
            nkv = c.value("num_key_value_heads", 0);
  const int hd = c.value("head_dim", nq ? H / nq : 0), window = c.value("sliding_window", 0);
  const int mask = dc.value("mask_token_id", -1);
  double theta = 0;
  std::string rope_type;
  read_rope(theta, rope_type);
  check(c.value("architectures", nlohmann::json::array()) == nlohmann::json::array({"DFlash2DraftModel"}),
        "architecture");
  check(c.contains("dflash_config"), "dflash_config");
  check(c.contains("is_causal") && c["is_causal"] == false, "is_causal false");
  bool sliding = NL > 0 && c.contains("layer_types") && c["layer_types"].size() == size_t(NL);
  if (sliding)
    for (const auto& lt : c["layer_types"]) sliding = sliding && lt == "sliding_attention";
  check(sliding && window >= min_win, "all layers sliding, a window of at least 2048");
  check(int(dc.value("conv_kernel_size", 0)) == 2, "conv taps 2");
  check(dc.value("conv_group_size", 0) == 16, "conv group 16");
  check(dc.value("selector_rank", 0) == rank && dc.value("selector_top_k", 0) == topk,
        "selector rank 256 / top-k 16");
  check(dc.value("block_size", 0) == min_block || dc.value("block_size", 0) == 16, "block 8 or 16");
  check(theta > 0 && rope_type == "default", "default rope");
  check(nq == 32 && nkv == 8 && hd == 128, "heads 32/8 x 128");
  check(c.value("rms_norm_eps", 1e-6f) == 1e-6f, "eps 1e-6");
  check(dc.value("input_embedding_scale", 1.0) == 1.0 && dc.value("output_multiplier", 1.0) == 1.0 &&
            dc.value("final_logit_softcapping", nlohmann::json()).is_null() &&
            c.value("final_logit_softcapping", nlohmann::json()).is_null(),
        "neutral embedding/output scales, no softcap");
  check(!c.value("tie_word_embeddings", false), "untied");
  check(H == t.hidden, "draft hidden == target hidden");
  check(vocab == t.vocab, "vocab == target vocab");
  bool in_range = dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array() && !dc["target_layer_ids"].empty();
  if (in_range)
    for (const auto& v : dc["target_layer_ids"])
      in_range = in_range && v.is_number_integer() && v.get<int>() >= 0 && v.get<int>() < t.layers;
  check(in_range, "target_layer_ids in range");
  check(H % 64 == 0 && I % 64 == 0, "hidden/intermediate multiples of 64");
  check(mask >= 0 && mask < vocab, "mask id");
  return bad;
}

}  // namespace ni
