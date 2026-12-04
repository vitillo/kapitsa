// CPU tests for Muse Glimmer config parsing, ring sizing, and DFlash target config mapping (no model, no GPU).
#include "model/dflash_config.h"
#include "model/muse_glimmer_config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

using namespace ni;
using json = nlohmann::json;

namespace {

int g_fail = 0;

void check(bool ok, const char* name, const std::string& detail = "") {
  if (!ok) {
    fprintf(stderr, "FAIL %s%s%s\n", name, detail.empty() ? "" : ": ", detail.c_str());
    ++g_fail;
  } else {
    printf("PASS %s\n", name);
  }
}

json make_official_config() {
  json layer_types = json::array();
  json rope_thetas = json::array();
  for (int b = 0; b < 13; ++b) {
    for (int i = 0; i < 3; ++i) {
      layer_types.push_back("sliding_attention");
      rope_thetas.push_back(500000.0);
    }
    layer_types.push_back("full_attention");
    rope_thetas.push_back(0.0);
  }
  return json{
      {"model_type", "muse_glimmer"},
      {"architectures", json::array({"MuseGlimmerForConditionalGeneration"})},
      {"text_config",
       {{"model_type", "muse_glimmer_text"},
        {"hidden_size", 6656},
        {"intermediate_size", 19968},
        {"num_hidden_layers", 52},
        {"num_attention_heads", 32},
        {"num_key_value_heads", 2},
        {"head_dim", 128},
        {"vocab_size", 202048},
        {"max_position_embeddings", 131072},
        {"sliding_window", 2048},
        {"rms_norm_eps", 1e-5},
        {"post_norm_eps", 1e-8},
        {"qk_scale_factor", 3.87},
        {"output_multiplier", 0.19611613513818404},
        {"final_logit_softcapping", 20.0},
        {"tie_word_embeddings", false},
        {"bos_token_id", 200000},
        {"eos_token_id", 200001},
        {"layer_types", layer_types},
        {"layer_rope_theta", rope_thetas}}},
  };
}

}  // namespace

int main() {
  const json official = make_official_config();
  const json gen = json{{"bos_token_id", 200000}, {"eos_token_id", json::array({200001, 200008})},
                        {"temperature", 1.0},     {"top_p", 0.95},
                        {"top_k", 64}};

  // 1. Official nested multimodal config + generation_config.json
  {
    check(is_muse_glimmer_config(official), "detects nested muse_glimmer config");
    MuseGlimmerConfig c;
    const std::string err = parse_muse_glimmer_config(official, gen, c);
    check(err.empty(), "parses official nested config", err);
    check(c.hidden == 6656 && c.intermediate == 19968 && c.layers == 52 && c.vocab == 202048, "core dimensions");
    check(c.hq == 32 && c.hkv == 2 && c.hd == 128 && c.window == 2048, "attention geometry");
    check(std::fabs(c.eps - 1e-5f) < 1e-9f && std::fabs(c.post_eps - 1e-8f) < 1e-12f, "pre/post norm eps");
    check(std::fabs(c.qk_scale - 3.87f / std::sqrt(128.0f)) < 1e-5f && std::fabs(c.logit_cap - 20.0f) < 1e-5f,
          "qk_scale + softcap");
    check(std::fabs(c.output_mult - 0.19611613513818404f) < 1e-6f, "output_multiplier");
    check(c.eos.size() == 2 && c.eos[0] == 200001 && c.eos[1] == 200008, "merged EOS ids from generation_config");
    check(c.default_bits == 16 && c.default_gs == 64, "BF16 default when unquantized");
    const int full_n = int(std::count(c.kind.begin(), c.kind.end(), 'F'));
    const int swa_n = int(std::count(c.kind.begin(), c.kind.end(), 'S'));
    check(full_n == 13 && swa_n == 39, "39 sliding + 13 full layers");
    check(c.rope_theta[0] == 500000.0 && c.rope_theta[3] == 0.0, "3:1 RoPE / NoPE pattern");
    check(muse_glimmer_ring_rows(c.window) == 2080, "ring rows = 2080 (2048 + 32 spare)");

    // DFlashTargetConfig bridge accepts Muse-Glimmer-30B-assistant config directly
    const DFlashTargetConfig dt = muse_glimmer_dflash_config(c);
    const json assistant = json{
        {"architectures", json::array({"MuseGlimmerAssistantModel"})},
        {"model_type", "muse_glimmer_assistant"},
        {"block_size", 16},
        {"head_dim", 128},
        {"hidden_size", 6656},
        {"intermediate_size", 19968},
        {"layer_types", json::array({"sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
                                     "sliding_attention"})},
        {"mask_token_id", 201818},
        {"num_attention_heads", 32},
        {"num_hidden_layers", 5},
        {"num_key_value_heads", 8},
        {"rms_norm_eps", 1e-5},
        {"rope_parameters", {{"rope_theta", 500000.0}, {"rope_type", "default"}}},
        {"sliding_window", 2048},
        {"target_layer_ids", json::array({1, 13, 25, 37, 49})},
    };
    check(dflash_config_problems(assistant, dt).empty(), "MuseGlimmerConfig bridges cleanly to DFlash assistant");
  }

  // 2. Standalone text_config + mixed per-module quantization (4-bit default + 8-bit overrides)
  {
    json text_only = official["text_config"];
    text_only["quantization"] = {
        {"group_size", 64},
        {"bits", 4},
        {"model.embed_tokens", {{"bits", 8}, {"group_size", 64}}},
        {"model.layers.1.mlp.up_proj", {{"bits", 8}, {"group_size", 64}}},
    };
    check(is_muse_glimmer_config(text_only), "detects standalone muse_glimmer_text config");
    MuseGlimmerConfig c;
    const std::string err = parse_muse_glimmer_config(text_only, json(), c);
    check(err.empty(), "parses standalone text config with mixed quant", err);
    check(c.default_bits == 4 && c.default_gs == 64, "default 4-bit g64");
    check(c.mod_quant.at("model.embed_tokens").first == 8 && c.mod_quant.at("model.layers.1.mlp.up_proj").first == 8,
          "per-module 8-bit overrides parsed");
  }

  // 3. Negative checks
  {
    MuseGlimmerConfig c;
    check(!is_muse_glimmer_config(json{{"model_type", "qwen3_5"}}), "rejects non-muse_glimmer model_type");
    json bad_hd = official;
    bad_hd["text_config"]["head_dim"] = 256;
    check(!parse_muse_glimmer_config(bad_hd, json(), c).empty(), "rejects head_dim != 128");
    json bad_gqa = official;
    bad_gqa["text_config"]["num_key_value_heads"] = 4;
    check(!parse_muse_glimmer_config(bad_gqa, json(), c).empty(), "rejects GQA != 16:1");
  }

  printf("\n%s (%d failure(s))\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
  return g_fail ? 1 : 0;
}
