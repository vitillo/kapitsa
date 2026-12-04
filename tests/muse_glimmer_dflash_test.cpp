// CPU tests for DFlashTargetConfig / MuseGlimmerAssistantModel config validation (no model, no GPU).
#include "model/dflash_config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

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

bool has_err(const std::vector<std::string>& bad, const char* needle) {
  return std::any_of(bad.begin(), bad.end(), [&](const std::string& s) { return s.find(needle) != std::string::npos; });
}

std::string join(const std::vector<std::string>& v) {
  std::string out;
  for (const auto& s : v) out += "[" + s + "] ";
  return out;
}

DFlashTargetConfig muse_glimmer_target() {
  DFlashTargetConfig t;
  t.hidden = 6656;
  t.layers = 52;
  t.vocab = 202048;
  t.dense_I = 19968;
  t.eos = {200001, 200008};
  return t;
}

json muse_assistant_config() {
  // Matches meta-models/Muse-Glimmer-30B-assistant/config.json (notably: no vocab_size, no dflash_config wrapper).
  return json::parse(R"({
    "architectures": ["MuseGlimmerAssistantModel"],
    "attention_dropout": 0,
    "block_size": 16,
    "bos_token_id": 200000,
    "dtype": "bfloat16",
    "eos_token_id": 200001,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 6656,
    "intermediate_size": 19968,
    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"],
    "mask_token_id": 201818,
    "max_position_embeddings": 131072,
    "model_type": "muse_glimmer_assistant",
    "num_attention_heads": 32,
    "num_hidden_layers": 5,
    "num_key_value_heads": 8,
    "pad_token_id": 200018,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    "sliding_window": 2048,
    "target_layer_ids": [1, 13, 25, 37, 49]
  })");
}

}  // namespace

int main() {
  const DFlashTargetConfig mg = muse_glimmer_target();
  const json base = muse_assistant_config();

  // 1. Real Muse Glimmer assistant config passes cleanly and classifies as v1
  check(dflash_is_muse_assistant(base), "classifies as MuseGlimmerAssistantModel");
  check(dflash_is_v1(base), "MuseGlimmerAssistantModel uses v1 drafter path");
  {
    const auto bad = dflash_config_problems(base, mg);
    check(bad.empty(), "official Muse-Glimmer-30B-assistant config accepted", join(bad));
  }

  // 2. Explicit matching vocab_size passes; mismatched vocab_size fails
  {
    json c = base;
    c["vocab_size"] = 202048;
    check(dflash_config_problems(c, mg).empty(), "explicit matching vocab_size accepted");
    c["vocab_size"] = 151936;
    check(has_err(dflash_config_problems(c, mg), "vocab"), "mismatched vocab_size rejected");
  }

  // 3. Wrong hidden_size, out-of-range target_layer_ids, wrong head counts, small sliding window, bad mask id
  {
    json c = base;
    c["hidden_size"] = 4096;
    check(has_err(dflash_config_problems(c, mg), "draft hidden"), "wrong hidden_size rejected");
  }
  {
    json c = base;
    c["target_layer_ids"] = json::array({1, 13, 25, 37, 52});
    check(has_err(dflash_config_problems(c, mg), "target_layer_ids"), "target_layer_id == layers rejected");
  }
  {
    json c = base;
    c["num_key_value_heads"] = 2;
    check(has_err(dflash_config_problems(c, mg), "heads 32/8"), "wrong KV head count rejected");
  }
  {
    json c = base;
    c["sliding_window"] = 1024;
    check(has_err(dflash_config_problems(c, mg), "sliding window"), "sliding window < 2048 rejected");
  }
  {
    json c = base;
    c["mask_token_id"] = 202048;
    check(has_err(dflash_config_problems(c, mg), "mask id"), "mask_token_id >= vocab rejected");
  }
  {
    json c = base;
    c["rms_norm_eps"] = 1e-2;
    check(has_err(dflash_config_problems(c, mg), "eps"), "eps > 1e-4 rejected");
  }

  // 4. Existing DFlash2DraftModel check stays intact (including stream_mean reduction and dflash_config requirement)
  {
    DFlashTargetConfig qwen;
    qwen.hidden = 2048;
    qwen.layers = 32;
    qwen.vocab = 248320;
    qwen.hc = 4;
    json d2 = json::parse(R"({
      "architectures": ["DFlash2DraftModel"],
      "is_causal": false,
      "num_hidden_layers": 5,
      "hidden_size": 2048,
      "intermediate_size": 6144,
      "vocab_size": 248320,
      "num_attention_heads": 32,
      "num_key_value_heads": 8,
      "head_dim": 128,
      "sliding_window": 2048,
      "layer_types": ["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],
      "rms_norm_eps": 1e-6,
      "rope_theta": 10000000.0,
      "dflash_config": {
        "block_size": 8,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "mask_token_id": 248070,
        "target_layer_ids": [1, 8, 16, 24, 31],
        "target_hidden_reduction": "stream_mean"
      }
    })");
    check(!dflash_is_v1(d2), "DFlash2DraftModel is not v1");
    check(dflash_config_problems(d2, qwen).empty(), "DFlash2DraftModel with stream_mean accepted");
    d2["dflash_config"]["target_hidden_reduction"] = "none";
    check(has_err(dflash_config_problems(d2, qwen), "stream_mean"), "mismatched target_hidden_reduction rejected");
  }

  printf("\n%s (%d failure(s))\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
  return g_fail ? 1 : 0;
}
