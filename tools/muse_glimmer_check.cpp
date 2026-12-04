// Self-consistency and golden-logit parity checker for Muse Glimmer on Apple Silicon.
//
//   muse_glimmer_check <model_dir> [--dflash <assistant_dir>] [--golden <golden.json>] [--steps N]
//
// Takes the GPU lock ($BENCH_GPU_LOCK, default /tmp/kapitsa-gpu.lock) unless NI_LOCK_HELD=1 or NACE_GPU_LOCK_HELD=1.
// Without --golden: checks decode-vs-prefill, decode-vs-verify (chain), decode-vs-tree-verify (KFlash), and optional
// DFlash greedy parity on a real checkpoint. With --golden: also checks tokenizer IDs, top-10 logits, and greedy rollout
// against a reference JSON produced from PyTorch or MLX.
#include "bench/bench.h"
#include "metal/gpu.h"
#include "model/dflash2.h"
#include "model/muse_glimmer.h"
#include "model/sampler.h"
#include "tokenizer/tokenizer.h"
#include "util/log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace ni;
using json = nlohmann::json;

namespace {

int argmax(const float* p, int V) {
  int best = 0;
  for (int i = 1; i < V; ++i)
    if (p[i] > p[best]) best = i;
  return best;
}

float max_abs_diff(const float* a, const float* b, int V) {
  float m = 0.0f;
  for (int i = 0; i < V; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: muse_glimmer_check <model_dir> [--dflash <dir>] [--golden <file.json>] [--steps N]\n");
    return 2;
  }
  const std::string dir = argv[1];
  std::string dflash_dir, golden_path;
  int steps = 16;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--dflash" && i + 1 < argc) dflash_dir = argv[++i];
    else if (a == "--golden" && i + 1 < argc) golden_path = argv[++i];
    else if (a == "--steps" && i + 1 < argc) steps = std::max(8, atoi(argv[++i]));
    else fatal("unknown argument: %s", a.c_str());
  }

  bench::GpuLock lock;
  if (!bench::GpuLock::held_by_caller()) lock.acquire();

  Tokenizer tok;
  tok.load(dir + "/tokenizer.json");
  MuseGlimmer model(dir, 512);
  Gpu& gpu = Gpu::get();
  const int V = model.vocab();
  SamplingParams greedy;
  greedy.temperature = 0.0f;
  greedy.top_p = 1.0f;
  greedy.top_k = 1;

  int fails = 0;
  auto report = [&](bool ok, const char* name, const std::string& detail) {
    printf("%s %s (%s)\n", ok ? "PASS" : "FAIL", name, detail.c_str());
    if (!ok) ++fails;
  };

  // 1. Self-consistency: prefill (T=16) vs step-by-step decode vs 8-row verify vs 8-row KFlash tree verify
  {
    const std::string text =
        "<|begin_of_text|><|start|>user<|message|>Explain how sliding window attention works in one concise sentence.<|eot|><|start|>assistant";
    std::vector<int> ids = tok.encode(text);
    if (int(ids.size()) < 16) fatal("prompt too short (%zu tokens)", ids.size());
    const int n = int(ids.size());

    // Reference: step-by-step teacher-forced decode of every prompt token
    auto s_step = model.new_seq(512, 512);
    for (int i = 0; i < n; ++i) s_step->tokens()[i] = ids[size_t(i)];
    std::vector<std::vector<float>> step_logits(static_cast<size_t>(n), std::vector<float>(static_cast<size_t>(V)));
    for (int i = 0; i < n; ++i) {
      auto e = gpu.begin();
      model.encode_step(*e, *s_step, i, greedy, uint32_t(i), true);
      e->commit_and_wait();
      memcpy(step_logits[size_t(i)].data(), model.logits(), size_t(V) * 4);
      if (i + 1 < n) s_step->tokens()[i + 1] = ids[size_t(i + 1)];  // teacher-forced: restore prompt token
    }

    // Prefill all n tokens in one pass (exercises prefill GEMMs + attention + mg_post_norm_add_half)
    auto s_pf = model.new_seq(512, 512);
    for (int i = 0; i < n; ++i) s_pf->tokens()[i] = ids[size_t(i)];
    {
      auto e = gpu.begin();
      model.encode_prefill(*e, *s_pf, 0, n, greedy, uint32_t(n - 1), true);
      e->commit_and_wait();
    }
    const float pf_diff = max_abs_diff(step_logits[size_t(n - 1)].data(), model.logits(), V);
    const bool pf_top1 = argmax(step_logits[size_t(n - 1)].data(), V) == argmax(model.logits(), V);
    report(pf_top1 && pf_diff < 0.25f, "prefill vs step decode",
           "max_diff=" + std::to_string(pf_diff) + " top1=" + (pf_top1 ? "match" : "MISMATCH"));

    // 8-row chain verify on the trailing 8 tokens after prefilling n - 8
    const int P = n - 8;
    auto s_vf = model.new_seq(512, 512);
    for (int i = 0; i < n; ++i) s_vf->tokens()[i] = ids[size_t(i)];
    {
      auto e = gpu.begin();
      model.encode_prefill(*e, *s_vf, 0, P, greedy, 0, false);
      model.encode_verify(*e, *s_vf, P, 8, greedy, uint32_t(P), true);
      e->commit_and_wait();
    }
    float vf_diff = 0.0f;
    bool vf_top1 = true;
    for (int r = 0; r < 8; ++r) {
      const float* row = model.logits() + size_t(r) * size_t(V);
      vf_diff = std::max(vf_diff, max_abs_diff(step_logits[size_t(P + r)].data(), row, V));
      vf_top1 = vf_top1 && (argmax(step_logits[size_t(P + r)].data(), V) == argmax(row, V));
    }
    report(vf_top1 && vf_diff < 0.25f, "8-row verify vs step decode",
           "max_diff=" + std::to_string(vf_diff) + " top1=" + (vf_top1 ? "match" : "MISMATCH"));

    // 8-row KFlash tree verify (chain descriptor) + KV compaction
    Buffer tree = gpu.alloc(size_t(kf::kWords) * 4, "mg_chk_tree");
    memset(tree.ptr(), 0, tree.size);
    int32_t* tw = tree.as<int32_t>();
    tw[kf::kN] = 8; tw[kf::kNodes] = 8; tw[kf::kCap] = 8; tw[kf::kA] = 7;
    for (int r = 0; r < 8; ++r) {
      tw[kf::kPar + r] = r - 1;
      tw[kf::kDep + r] = r;
      tw[kf::kMask + r] = int32_t(~0u >> (31 - r));
      tw[kf::kPath + r] = r;
    }
    auto s_tr = model.new_seq(512, 512);
    for (int i = 0; i < n; ++i) s_tr->tokens()[i] = ids[size_t(i)];
    {
      auto e = gpu.begin();
      model.encode_prefill(*e, *s_tr, 0, P, greedy, 0, false);
      model.set_verify_tree(&tree);
      model.encode_verify(*e, *s_tr, P, 8, greedy, uint32_t(P), true);
      model.set_verify_tree(nullptr);
      model.encode_kv_tree_compact(*e, *s_tr, P, tree);
      e->commit_and_wait();
    }
    float tr_diff = 0.0f;
    bool tr_top1 = true;
    for (int r = 0; r < 8; ++r) {
      const float* row = model.logits() + size_t(r) * size_t(V);
      tr_diff = std::max(tr_diff, max_abs_diff(step_logits[size_t(P + r)].data(), row, V));
      tr_top1 = tr_top1 && (argmax(step_logits[size_t(P + r)].data(), V) == argmax(row, V));
    }
    report(tr_top1 && tr_diff < 0.25f, "KFlash tree verify vs step decode",
           "max_diff=" + std::to_string(tr_diff) + " top1=" + (tr_top1 ? "match" : "MISMATCH"));

    // 2. Optional DFlash + KFlash end-to-end greedy rollout check vs plain decode
    if (!dflash_dir.empty()) {
      DFlash2 dfl(model, dflash_dir);
      auto dseq = dfl.new_seq();
      auto s_plain = model.new_seq(512, 512);
      auto s_dfl = model.new_seq(512, 512);
      for (int i = 0; i < n; ++i) s_plain->tokens()[i] = s_dfl->tokens()[i] = ids[size_t(i)];
      // Plain greedy rollout of `steps` tokens
      {
        auto e = gpu.begin();
        model.encode_prefill(*e, *s_plain, 0, n, greedy, 0, true);
        e->commit_and_wait();
      }
      for (int i = 1; i < steps; ++i) {
        auto e = gpu.begin();
        model.encode_step(*e, *s_plain, n + i - 1, greedy, uint32_t(i), true);
        e->commit_and_wait();
      }
      // DFlash greedy rollout of `steps` tokens
      dfl.begin_prefill(n, 0);
      {
        auto e = gpu.begin();
        model.encode_prefill(*e, *s_dfl, 0, n, greedy, 0, true);
        dfl.encode_prefill_commit(*e, *dseq);
        e->commit_and_wait();
      }
      dfl.end_prefill();
      int pos = n, emitted = 1, cycles = 0;
      while (emitted < steps) {
        auto e = gpu.begin();
        dfl.encode_cycle(*e, *s_dfl, *dseq, pos, 0, dfl.verify_depth(), greedy);
        e->commit_and_wait();
        const int m = dfl.accepted() + 1;
        auto ec = gpu.begin();
        dfl.encode_commit(*ec, *dseq, m);
        ec->commit_and_wait();
        pos += m;
        emitted += m;
        ++cycles;
      }
      int match = 0;
      for (int i = 0; i < steps; ++i)
        if (s_plain->tokens()[n + i] == s_dfl->tokens()[n + i]) ++match;
      report(match == steps, "DFlash greedy rollout vs plain decode",
             std::to_string(match) + "/" + std::to_string(steps) + " tokens matched (" +
                 std::to_string(double(emitted - 1) / std::max(1, cycles)) + " tok/cycle)");
    }
  }

  // 3. Optional external PyTorch/MLX golden comparison
  if (!golden_path.empty()) {
    std::ifstream gf(golden_path);
    if (!gf) fatal("cannot open golden file: %s", golden_path.c_str());
    const json golden = json::parse(gf);
    for (const auto& p : golden.at("prompts")) {
      const std::string name = p.at("name").get<std::string>();
      const std::string text = p.at("text").get<std::string>();
      const std::vector<int> want_ids = p.at("ids").get<std::vector<int>>();
      const std::vector<int> got_ids = tok.encode(text);
      if (got_ids != want_ids) {
        report(false, ("golden[" + name + "] tokenizer").c_str(),
               "got " + std::to_string(got_ids.size()) + " vs want " + std::to_string(want_ids.size()));
        continue;
      }
      auto s = model.new_seq(512, 512);
      for (size_t i = 0; i < got_ids.size(); ++i) s->tokens()[i] = got_ids[i];
      {
        auto e = gpu.begin();
        model.encode_prefill(*e, *s, 0, int(got_ids.size()), greedy, 0, true);
        e->commit_and_wait();
      }
      const float* lg = model.logits();
      const std::vector<int> top10_ids = p.at("top10_ids").get<std::vector<int>>();
      const std::vector<float> top10_vals = p.at("top10_vals").get<std::vector<float>>();
      float max_d = 0.0f;
      for (size_t i = 0; i < top10_ids.size(); ++i)
        max_d = std::max(max_d, std::fabs(lg[top10_ids[i]] - top10_vals[i]));
      const bool top1 = argmax(lg, V) == top10_ids[0];
      report(top1 && max_d < 0.5f, ("golden[" + name + "] logits").c_str(),
             "top1=" + std::string(top1 ? "match" : "MISMATCH") + " top10_max_diff=" + std::to_string(max_d));
    }
  }

  printf("\n%s (%d failure(s))\n", fails ? "FAILED" : "ALL PASSED", fails);
  return fails ? 1 : 0;
}
