// CPU tests for Muse Glimmer's ATEM output parser and chat template rewrite (no model, no GPU).
#include "engine/muse_glimmer_template.h"
#include "engine/output_parser.h"
#include "tokenizer/tokenizer.h"

#include <minja/chat-template.hpp>
#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

using namespace ni;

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

// Synthetic BPE tokenizer matching Muse Glimmer's special tokens and byte-level vocabulary (for pure-CPU tests).
std::string write_synthetic_tokenizer() {
  nlohmann::json vocab = nlohmann::json::object();
  // GPT-2 byte-to-unicode table for printable ASCII and whitespace
  auto add_b2u = [&](int b, int cp) {
    std::string u;
    if (cp < 0x80) u += char(cp);
    else {
      u += char(0xC0 | (cp >> 6));
      u += char(0x80 | (cp & 0x3F));
    }
    vocab[u] = b;
  };
  int extra = 256;
  for (int b = 0; b < 256; ++b) {
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) add_b2u(b, b);
    else add_b2u(b, extra++);
  }
  nlohmann::json added = nlohmann::json::array({
      {{"id", 200000}, {"content", "<|begin_of_text|>"}, {"special", true}},
      {{"id", 200001}, {"content", "<|end_of_text|>"}, {"special", true}},
      {{"id", 200007}, {"content", "<|eom|>"}, {"special", true}},
      {{"id", 200008}, {"content", "<|eot|>"}, {"special", true}},
      {{"id", 200022}, {"content", "<|start|>"}, {"special", true}},
      {{"id", 200023}, {"content", "<|message|>"}, {"special", true}},
  });
  nlohmann::json j = {
      {"version", "1.0"},
      {"normalizer", nullptr},
      {"pre_tokenizer",
       {{"type", "Sequence"},
        {"pretokenizers",
         nlohmann::json::array({
             {{"type", "Split"},
              {"pattern",
               {{"Regex",
                 "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
                 "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
                 "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
                 "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
                 "\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}},
              {"behavior", "Isolated"},
              {"invert", false}},
             {{"type", "ByteLevel"}, {"add_prefix_space", false}, {"trim_offsets", true}, {"use_regex", false}},
         })}}},
      {"model", {{"type", "BPE"}, {"ignore_merges", true}, {"vocab", vocab}, {"merges", nlohmann::json::array()}}},
      {"added_tokens", added},
  };
  const std::string path = "/tmp/mg_synth_tokenizer.json";
  std::ofstream out(path);
  out << j.dump();
  return path;
}

struct RunOut {
  std::string reasoning, content;
  std::vector<ToolCall> calls;
  bool turn_over = false;
  int think_tokens = 0;
};

RunOut run_parser(const Tokenizer& tok, const std::string& raw, const ojson& tools, bool parse_tools = true) {
  OutputParser p(tok, -1, -1, -1, -1, false, parse_tools, tools, false, false, {}, CallFormat::MuseGlimmer);
  RunOut out;
  for (int id : tok.encode(raw)) {
    if (p.in_think()) ++out.think_tokens;
    ChatDelta d = p.push(id);
    out.reasoning += d.reasoning;
    out.content += d.content;
    for (auto& tc : d.tool_calls) out.calls.push_back(std::move(tc));
    if (p.turn_over()) {
      out.turn_over = true;
      break;
    }
  }
  ChatDelta end = p.finish(true);
  out.reasoning += end.reasoning;
  out.content += end.content;
  for (auto& tc : end.tool_calls) out.calls.push_back(std::move(tc));
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  Tokenizer tok;
  tok.load(write_synthetic_tokenizer());

  const ojson tools = ojson::parse(R"([
    {"type":"function","function":{
      "name":"weather.get",
      "description":"Get weather",
      "parameters":{"type":"object","properties":{
        "city":{"type":"string"},
        "days":{"type":"integer"},
        "metric":{"type":"boolean"},
        "tags":{"type":"array"}
      }}
    }},
    {"type":"function","function":{
      "name":"shell",
      "description":"Run cmd",
      "parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}
    }}
  ])");

  // 1. Reasoning followed by user answer (including multi-byte UTF-8)
  {
    const RunOut r = run_parser(
        tok, " to=self<|message|>step 1 -> 2<|eom|><|start|>assistant to=user<|message|>Hello café!<|eot|>", tools);
    check(r.reasoning == "step 1 -> 2", "reasoning channel extracted", r.reasoning);
    check(r.content == "Hello café!", "user channel extracted with UTF-8", r.content);
    check(r.calls.empty() && !r.turn_over, "no tool calls and no premature turn_over");
    check(r.think_tokens > 0, "reasoning tokens tracked via in_think()");
  }

  // 2. Parallel ATEM tool calls with typed parameters and preserved string whitespace
  {
    const std::string raw =
        " to=self<|message|>Checking two cities.<|eom|>"
        "<|start|>assistant to=weather.get<|message|>"
        "<atem:function_calls>\n<atem:invoke name=\"weather.get\">\n"
        "<atem:parameter name=\"city\"> London </atem:parameter>\n"
        "<atem:parameter name=\"days\">3</atem:parameter>\n"
        "<atem:parameter name=\"metric\">true</atem:parameter>\n"
        "<atem:parameter name=\"tags\">[\"rain\", \"wind\"]</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eom|>"
        "<|start|>assistant to=shell<|message|>"
        "<atem:function_calls>\n<atem:invoke name=\"shell\">\n"
        "<atem:parameter name=\"cmd\">echo \"hi\"\n</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls><|eot|>";
    const RunOut r = run_parser(tok, raw, tools);
    check(r.reasoning == "Checking two cities.", "parallel calls reasoning", r.reasoning);
    check(r.content.empty(), "parallel calls emit no stray content", r.content);
    check(r.calls.size() == 2, "two parallel calls parsed", std::to_string(r.calls.size()));
    if (r.calls.size() == 2) {
      const ojson a0 = ojson::parse(r.calls[0].arguments);
      check(r.calls[0].name == "weather.get", "call 0 name");
      check(a0["city"] == " London ", "string parameter preserves leading/trailing spaces", a0.dump());
      check(a0["days"] == 3 && a0["days"].is_number_integer(), "integer parameter typed", a0.dump());
      check(a0["metric"] == true && a0["metric"].is_boolean(), "boolean parameter typed", a0.dump());
      check(a0["tags"].is_array() && a0["tags"].size() == 2, "array parameter typed", a0.dump());
      const ojson a1 = ojson::parse(r.calls[1].arguments);
      check(r.calls[1].name == "shell" && a1["cmd"] == "echo \"hi\"\n", "call 1 preserves quotes & newline",
            a1.dump());
    }
  }

  // 3. Unheaded answer fallback (model skips header and writes directly)
  {
    const RunOut r = run_parser(tok, "Direct plain answer without header.", tools);
    check(r.content == "Direct plain answer without header.", "unheaded fallback", r.content);
    check(r.reasoning.empty() && r.calls.empty(), "unheaded has no reasoning/calls");
  }

  // 4. Non-assistant header stops turn (model tries to hallucinate a tool output)
  {
    const std::string raw =
        " to=shell<|message|><atem:function_calls><atem:invoke name=\"shell\">"
        "<atem:parameter name=\"cmd\">ls</atem:parameter></atem:invoke></atem:function_calls><|eom|>"
        "<|start|>tool shell<|message|><tool_output>hallucinated</tool_output><|eot|>";
    const RunOut r = run_parser(tok, raw, tools);
    check(r.turn_over, "non-assistant header sets turn_over");
    check(r.calls.size() == 1 && r.calls[0].name == "shell", "real tool call emitted before turn_over");
    check(r.content.empty(), "hallucinated tool output suppressed", r.content);
  }

  // 5. Malformed ATEM body surfaces as content instead of vanishing
  {
    const RunOut r = run_parser(tok, " to=shell<|message|>not valid atem<|eot|>", tools);
    check(r.calls.empty() && r.content == "not valid atem", "malformed ATEM surfaces as content", r.content);
  }

  // 6. Reasoning effort -> reasoning_strength mapping
  {
    check(muse_glimmer_reasoning_strength(ojson{{"reasoning_effort", "low"}}) == "low", "effort low");
    check(muse_glimmer_reasoning_strength(ojson{{"reasoning_effort", "medium"}}) == "medium", "effort medium");
    check(muse_glimmer_reasoning_strength(ojson{{"reasoning_effort", "high"}}) == "high", "effort high");
    check(muse_glimmer_reasoning_strength(ojson{{"reasoning_effort", "xhigh"}}) == "xhigh", "effort xhigh");
    check(muse_glimmer_reasoning_strength(ojson{{"reasoning_effort", "max"}}) == "xhigh", "effort max -> xhigh");
    check(muse_glimmer_reasoning_strength(ojson{{"enable_thinking", false}}) == "low", "enable_thinking false -> low");
    check(muse_glimmer_reasoning_strength(ojson{{"reasoning_strength", "low"}, {"reasoning_effort", "high"}}).empty(),
          "explicit reasoning_strength wins");
  }

  // 7. Real chat_template.jinja rendering under vendored minja (optional path arg, plus built-in snippet check)
  {
    std::string tmpl_src;
    if (argc > 1) {
      std::ifstream f(argv[1]);
      tmpl_src.assign(std::istreambuf_iterator<char>(f), {});
    } else {
      tmpl_src =
          "{%- set s = messages[0]['content'] | replace('Reasoning effort', 'Reasoning strength') -%}"
          "{{- bos_token + '<|start|>system<|message|>' + s + '<|eot|><|start|>assistant' -}}";
    }
    minja::chat_template tmpl(muse_glimmer_template(tmpl_src), "<|begin_of_text|>", "<|eot|>");
    minja::chat_template_inputs in;
    in.messages = ojson::array({
        {{"role", "system"}, {"content", "Be concise. Reasoning effort: low."}},
        {{"role", "user"}, {"content", "What is the weather in London?"}},
        {{"role", "assistant"},
         {"reasoning_content", "Call weather.get"},
         {"tool_calls",
          ojson::array({{{"id", "call_1"},
                         {"type", "function"},
                         {"function", {{"name", "weather.get"}, {"arguments", {{"city", "London"}, {"days", 2}}}}}}})}},
        {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "Rainy, 12C"}},
    });
    in.tools = tools;
    in.add_generation_prompt = true;
    in.extra_context = ojson{{"reasoning_strength", "medium"}};
    minja::chat_template_options opt;
    opt.apply_polyfills = false;
    const std::string rendered = tmpl.apply(in, opt);
    check(rendered.find("<|begin_of_text|><|start|>system<|message|>") != std::string::npos, "minja renders BOS + system");
    check(rendered.find("Reasoning strength: low.") != std::string::npos, "minja | replace rewrite works", rendered);
    check(rendered.size() >= 18 && rendered.compare(rendered.size() - 18, 18, "<|start|>assistant") == 0,
          "minja generation prompt ends with <|start|>assistant");
    if (argc > 1) {
      check(rendered.find("<atem:invoke name=\"weather.get\">") != std::string::npos, "minja renders ATEM tool call");
      check(rendered.find("<tool_output name=\"weather.get\">") != std::string::npos, "minja renders tool output");
    }
  }

  printf("\n%s (%d failure(s))\n", g_fail ? "FAILED" : "ALL PASSED", g_fail);
  return g_fail ? 1 : 0;
}
