// Muse Glimmer ATEM chat-template helpers (pure C++ / header-only so CPU tests link without Metal).
#pragma once

#include <nlohmann/json.hpp>

#include <cctype>
#include <string>

namespace ni {

// Muse Glimmer's chat_template.jinja normalizes "Reasoning effort" with Jinja2's `| replace(a, b)` filter on
// `render_content(message['content'])`. Vendored minja has no `replace` filter (only string `.replace(a, b)`),
// and its expression parser handles a function call after its `.method()` loop — so `f(x).replace(...)` only
// parses when the call receiver is parenthesized as `(f(x)).replace(...)`.
inline std::string muse_glimmer_template(std::string src) {
  static const std::string kNeedle = "| replace(";
  size_t at = 0;
  while ((at = src.find(kNeedle, at)) != std::string::npos) {
    size_t start = at;
    while (start > 0 && (src[start - 1] == ' ' || src[start - 1] == '\t' || src[start - 1] == '\r' || src[start - 1] == '\n'))
      --start;
    src.replace(start, at - start + kNeedle.size(), ".replace(");
    // If the receiver immediately before `.replace(` is an unparenthesized call `fn(...)`, wrap it in `(...)`.
    if (start > 0 && src[start - 1] == ')') {
      int depth = 0;
      size_t j = start;
      while (j > 0) {
        --j;
        if (src[j] == ')') ++depth;
        else if (src[j] == '(' && --depth == 0) break;
      }
      if (depth == 0 && j > 0 &&
          (std::isalnum(static_cast<unsigned char>(src[j - 1])) || src[j - 1] == '_')) {
        size_t fn = j;
        while (fn > 0 && (std::isalnum(static_cast<unsigned char>(src[fn - 1])) || src[fn - 1] == '_')) --fn;
        // Skip wrapping if this is already a method call (preceded by `.`) such as chained `.replace(...).replace(`.
        if (fn == 0 || src[fn - 1] != '.') {
          src.insert(start, ")");
          src.insert(fn, "(");
          start += 2;
        }
      }
    }
    at = start + 9;
  }
  return src;
}

// Maps OpenAI / Anthropic reasoning switches (reasoning_effort, enable_thinking) to Muse Glimmer's
// `reasoning_strength` template kwarg (`low`, `medium`, `high`, `xhigh`). Returns empty string when the
// caller already set `reasoning_strength` or no mapping applies.
inline std::string muse_glimmer_reasoning_strength(const nlohmann::ordered_json& kwargs) {
  if (kwargs.contains("reasoning_strength") && kwargs["reasoning_strength"].is_string() &&
      !kwargs["reasoning_strength"].get<std::string>().empty())
    return "";
  const auto et = kwargs.find("enable_thinking");
  if (et != kwargs.end() && et->is_boolean() && !et->get<bool>()) return "low";
  const auto re = kwargs.find("reasoning_effort");
  if (re != kwargs.end() && re->is_string()) {
    const std::string& v = re->get_ref<const std::string&>();
    if (v == "minimal" || v == "none" || v == "off" || v == "low") return "low";
    if (v == "medium") return "medium";
    if (v == "high") return "high";
    if (v == "xhigh" || v == "max") return "xhigh";
  }
  return "";
}

}  // namespace ni
