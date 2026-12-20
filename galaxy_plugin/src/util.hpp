#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <vector>

namespace galaxy {

using json = nlohmann::json;

// ---------- time / ids / hashes ----------
std::string now_iso();
std::string new_id(const std::string& prefix);
std::string sha256_hex(const std::string& data);
std::string hash_short(const std::string& data, size_t hex_chars = 12);

// ---------- basic string helpers ----------
std::string trim(const std::string& s);
std::string to_lower_ascii(std::string s);
bool starts_with(const std::string& s, const std::string& prefix);
bool ends_with(const std::string& s, const std::string& suffix);
bool contains(const std::string& s, const std::string& needle);
bool contains_ci(const std::string& s, const std::string& needle);
std::vector<std::string> split(const std::string& s, char delim);
std::string join(const std::vector<std::string>& parts, const std::string& sep);
std::string replace_all(std::string s, const std::string& from, const std::string& to);
std::string sanitize_id(const std::string& s, size_t max_len = 24);

// ---------- UTF-8 ----------
std::vector<std::string> utf8_chars(const std::string& s);
size_t utf8_len(const std::string& s);
std::string utf8_truncate(const std::string& s, size_t max_chars);
std::string utf8_tail(const std::string& s, size_t max_chars);
std::string utf8_slice(const std::string& s, size_t start, size_t count);
bool is_cjk_cp(uint32_t cp);
bool is_ascii_alnum(char c);

// ---------- JSON helpers ----------
std::string jdump(const json& j);
json jload(const std::string& s, const json& fallback = json::object());
std::string jstr(const json& j, const char* key, const std::string& def = "");
std::string jstr_any(const json& j, std::initializer_list<const char*> keys, const std::string& def = "");
bool jbool(const json& j, const char* key, bool def = false);
int jint(const json& j, const char* key, int def = 0);
int64_t jint64(const json& j, const char* key, int64_t def = 0);
double jnum(const json& j, const char* key, double def = 0.0);
json jarr(const json& j, const char* key);
json jobj(const json& j, const char* key);
std::vector<std::string> jstrs(const json& j, const char* key);
json as_string_array(const json& v);
json as_object_array(const json& v);
bool has_key(const json& j, const char* key);

// ---------- small math / text ----------
double clampd(double v, double lo, double hi);
double round4(double v);
std::string strip_markdown_fences(const std::string& raw);

// Extract the first usable JSON object from raw text: direct JSON, fenced block,
// or first balanced brace pair. Returns nullopt when nothing parses.
std::optional<json> extract_json_object(const std::string& raw);

// URL helpers (for building upstream URLs / thread keys; not a full parser).
std::string url_encode(const std::string& s);
std::string url_decode(const std::string& s);

}  // namespace galaxy
