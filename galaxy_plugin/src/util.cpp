#include "util.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>

namespace galaxy {

// ---------------------------------------------------------------------------
// time / ids / hashes
// ---------------------------------------------------------------------------

std::string now_iso() {
    using namespace std::chrono;
    auto now = system_clock::now();
    auto ms = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    std::time_t t = system_clock::to_time_t(now);
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                  tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec, static_cast<int>(ms.count()));
    return std::string(buf);
}

std::string new_id(const std::string& prefix) {
    static std::mutex mu;
    static std::mt19937_64 rng([] {
        std::random_device rd;
        std::seed_seq seq{rd(), rd(), rd(), rd(),
                          static_cast<unsigned>(std::chrono::high_resolution_clock::now().time_since_epoch().count())};
        return std::mt19937_64(seq);
    }());
    uint64_t v;
    {
        std::lock_guard<std::mutex> lock(mu);
        v = rng();
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return prefix + "_" + std::string(buf);
}

// ---------------------------------------------------------------------------
// SHA-256 (public-domain style compact implementation)
// ---------------------------------------------------------------------------

namespace {

inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

const uint32_t K256[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

std::string sha256_raw(const std::string& data) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::string msg = data;
    uint64_t bitlen = static_cast<uint64_t>(data.size()) * 8ULL;
    msg.push_back(static_cast<char>(0x80));
    while (msg.size() % 64 != 56) msg.push_back('\0');
    for (int i = 7; i >= 0; --i) msg.push_back(static_cast<char>((bitlen >> (i * 8)) & 0xff));
    for (size_t off = 0; off < msg.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const unsigned char* p = reinterpret_cast<const unsigned char*>(msg.data() + off + i * 4);
            w[i] = (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
                   (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t temp1 = hh + S1 + ch + K256[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    std::string out;
    out.resize(32);
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<char>((h[i] >> 24) & 0xff);
        out[i * 4 + 1] = static_cast<char>((h[i] >> 16) & 0xff);
        out[i * 4 + 2] = static_cast<char>((h[i] >> 8) & 0xff);
        out[i * 4 + 3] = static_cast<char>(h[i] & 0xff);
    }
    return out;
}

}  // namespace

std::string sha256_hex(const std::string& data) {
    static const char* hex = "0123456789abcdef";
    std::string raw = sha256_raw(data);
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) {
        out.push_back(hex[(c >> 4) & 0xf]);
        out.push_back(hex[c & 0xf]);
    }
    return out;
}

std::string hash_short(const std::string& data, size_t hex_chars) {
    std::string h = sha256_hex(data);
    if (hex_chars > h.size()) hex_chars = h.size();
    return h.substr(0, hex_chars);
}

// ---------------------------------------------------------------------------
// basic strings
// ---------------------------------------------------------------------------

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    auto ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v'; };
    while (a < b && ws(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && ws(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool contains(const std::string& s, const std::string& needle) {
    return !needle.empty() && s.find(needle) != std::string::npos;
}

bool contains_ci(const std::string& s, const std::string& needle) {
    if (needle.empty()) return false;
    return to_lower_ascii(s).find(to_lower_ascii(needle)) != std::string::npos;
}

std::vector<std::string> split(const std::string& s, char delim) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : s) {
        if (c == delim) {
            out.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

std::string join(const std::vector<std::string>& parts, const std::string& sep) {
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) out += sep;
        out += parts[i];
    }
    return out;
}

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    if (from.empty()) return s;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
    return s;
}

std::string sanitize_id(const std::string& s, size_t max_len) {
    std::string out;
    for (unsigned char c : s) {
        if (out.size() >= max_len) break;
        if (std::isalnum(c) || c == '_' || c == '-') out.push_back(static_cast<char>(c));
        else out.push_back('_');
    }
    if (out.empty()) out = "x";
    return out;
}

// ---------------------------------------------------------------------------
// UTF-8
// ---------------------------------------------------------------------------

namespace {
size_t decode_one(const std::string& s, size_t i, uint32_t& cp) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
        cp = c;
        return 1;
    }
    int len = 0;
    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 1; }
    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 2; }
    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 3; }
    else { cp = 0xFFFD; return 1; }
    if (i + static_cast<size_t>(len) >= s.size()) { cp = 0xFFFD; return 1; }
    for (int k = 1; k <= len; ++k) {
        unsigned char cc = static_cast<unsigned char>(s[i + k]);
        if ((cc & 0xC0) != 0x80) { cp = 0xFFFD; return 1; }
        cp = (cp << 6) | (cc & 0x3F);
    }
    return static_cast<size_t>(len) + 1;
}
}  // namespace

std::vector<std::string> utf8_chars(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < s.size()) {
        uint32_t cp = 0;
        size_t n = decode_one(s, i, cp);
        out.push_back(s.substr(i, n));
        i += n;
    }
    return out;
}

size_t utf8_len(const std::string& s) {
    size_t n = 0, i = 0;
    while (i < s.size()) {
        uint32_t cp = 0;
        i += decode_one(s, i, cp);
        ++n;
    }
    return n;
}

std::string utf8_slice(const std::string& s, size_t start, size_t count) {
    auto chars = utf8_chars(s);
    if (start >= chars.size()) return "";
    std::string out;
    for (size_t i = start; i < chars.size() && i < start + count; ++i) out += chars[i];
    return out;
}

std::string utf8_truncate(const std::string& s, size_t max_chars) {
    auto chars = utf8_chars(s);
    if (chars.size() <= max_chars) return s;
    std::string out;
    for (size_t i = 0; i < max_chars; ++i) out += chars[i];
    return out;
}

std::string utf8_tail(const std::string& s, size_t max_chars) {
    auto chars = utf8_chars(s);
    if (chars.size() <= max_chars) return s;
    std::string out;
    for (size_t i = chars.size() - max_chars; i < chars.size(); ++i) out += chars[i];
    return out;
}

bool is_cjk_cp(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0xF900 && cp <= 0xFAFF);
}

bool is_ascii_alnum(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) != 0;
}

// ---------------------------------------------------------------------------
// JSON helpers
// ---------------------------------------------------------------------------

std::string jdump(const json& j) {
    return j.dump(-1, ' ', false, json::error_handler_t::replace);
}

json jload(const std::string& s, const json& fallback) {
    if (s.empty()) return fallback;
    try {
        json j = json::parse(s);
        return j;
    } catch (...) {
        return fallback;
    }
}

bool has_key(const json& j, const char* key) {
    return j.is_object() && j.contains(key);
}

std::string jstr(const json& j, const char* key, const std::string& def) {
    if (!j.is_object() || !j.contains(key)) return def;
    const auto& v = j.at(key);
    if (v.is_string()) return v.get<std::string>();
    if (v.is_number_integer()) return std::to_string(v.get<int64_t>());
    if (v.is_number_unsigned()) return std::to_string(v.get<uint64_t>());
    if (v.is_number_float()) {
        std::ostringstream os;
        os << v.get<double>();
        return os.str();
    }
    if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    return def;
}

std::string jstr_any(const json& j, std::initializer_list<const char*> keys, const std::string& def) {
    for (const char* k : keys) {
        if (has_key(j, k)) {
            const auto& v = j.at(k);
            if (v.is_string() && !v.get<std::string>().empty()) return v.get<std::string>();
            if (v.is_number() || v.is_boolean()) return jstr(j, k, def);
        }
    }
    return def;
}

bool jbool(const json& j, const char* key, bool def) {
    if (!j.is_object() || !j.contains(key)) return def;
    const auto& v = j.at(key);
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number_integer()) return v.get<int64_t>() != 0;
    if (v.is_string()) {
        std::string s = to_lower_ascii(trim(v.get<std::string>()));
        if (s == "true" || s == "1" || s == "yes" || s == "on") return true;
        if (s == "false" || s == "0" || s == "no" || s == "off") return false;
    }
    return def;
}

int jint(const json& j, const char* key, int def) {
    if (!j.is_object() || !j.contains(key)) return def;
    const auto& v = j.at(key);
    try {
        if (v.is_number_integer()) return static_cast<int>(v.get<int64_t>());
        if (v.is_number_unsigned()) return static_cast<int>(v.get<uint64_t>());
        if (v.is_number_float()) return static_cast<int>(v.get<double>());
        if (v.is_string()) return std::stoi(trim(v.get<std::string>()));
        if (v.is_boolean()) return v.get<bool>() ? 1 : 0;
    } catch (...) {
    }
    return def;
}

int64_t jint64(const json& j, const char* key, int64_t def) {
    if (!j.is_object() || !j.contains(key)) return def;
    const auto& v = j.at(key);
    try {
        if (v.is_number_integer()) return v.get<int64_t>();
        if (v.is_number_unsigned()) return static_cast<int64_t>(v.get<uint64_t>());
        if (v.is_number_float()) return static_cast<int64_t>(v.get<double>());
        if (v.is_string()) return std::stoll(trim(v.get<std::string>()));
        if (v.is_boolean()) return v.get<bool>() ? 1 : 0;
    } catch (...) {
    }
    return def;
}

double jnum(const json& j, const char* key, double def) {
    if (!j.is_object() || !j.contains(key)) return def;
    const auto& v = j.at(key);
    try {
        if (v.is_number()) return v.get<double>();
        if (v.is_string()) return std::stod(trim(v.get<std::string>()));
        if (v.is_boolean()) return v.get<bool>() ? 1.0 : 0.0;
    } catch (...) {
    }
    return def;
}

json jarr(const json& j, const char* key) {
    if (j.is_object() && j.contains(key) && j.at(key).is_array()) return j.at(key);
    return json::array();
}

json jobj(const json& j, const char* key) {
    if (j.is_object() && j.contains(key) && j.at(key).is_object()) return j.at(key);
    return json::object();
}

std::vector<std::string> jstrs(const json& j, const char* key) {
    std::vector<std::string> out;
    if (!j.is_object() || !j.contains(key)) return out;
    const auto& v = j.at(key);
    if (v.is_string()) {
        out.push_back(v.get<std::string>());
    } else if (v.is_array()) {
        for (const auto& x : v) {
            if (x.is_string()) out.push_back(x.get<std::string>());
            else if (x.is_number() || x.is_boolean()) out.push_back(jstr(json{{"v", x}}, "v"));
        }
    }
    return out;
}

json as_string_array(const json& v) {
    json out = json::array();
    if (v.is_string()) {
        out.push_back(v.get<std::string>());
    } else if (v.is_array()) {
        for (const auto& x : v) {
            if (x.is_string()) out.push_back(x.get<std::string>());
            else if (x.is_number() || x.is_boolean()) out.push_back(jstr(json{{"v", x}}, "v"));
        }
    }
    return out;
}

json as_object_array(const json& v) {
    json out = json::array();
    if (v.is_array()) {
        for (const auto& x : v) {
            if (x.is_object()) out.push_back(x);
        }
    } else if (v.is_object()) {
        out.push_back(v);
    }
    return out;
}

double clampd(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

double round4(double v) {
    return std::round(v * 10000.0) / 10000.0;
}

std::string strip_markdown_fences(const std::string& raw) {
    std::string s = trim(raw);
    if (!starts_with(s, "```")) return s;
    size_t first_nl = s.find('\n');
    if (first_nl == std::string::npos) return s;
    std::string body = s.substr(first_nl + 1);
    size_t end = body.rfind("```");
    if (end != std::string::npos) body = body.substr(0, end);
    return trim(body);
}

namespace {
bool parse_whole_object(const std::string& s, json& out) {
    std::string t = trim(s);
    if (t.empty() || t.front() != '{') return false;
    try {
        json j = json::parse(t);
        if (j.is_object()) {
            out = j;
            return true;
        }
    } catch (...) {
    }
    return false;
}
}  // namespace

std::optional<json> extract_json_object(const std::string& raw) {
    std::string s = trim(raw);
    if (s.empty()) return std::nullopt;
    // strip UTF-8 BOM
    if (s.size() >= 3 && static_cast<unsigned char>(s[0]) == 0xEF &&
        static_cast<unsigned char>(s[1]) == 0xBB && static_cast<unsigned char>(s[2]) == 0xBF) {
        s = trim(s.substr(3));
    }
    json out;
    if (parse_whole_object(s, out)) return out;

    // fenced blocks
    size_t pos = 0;
    while (true) {
        size_t open = s.find("```", pos);
        if (open == std::string::npos) break;
        size_t nl = s.find('\n', open + 3);
        if (nl == std::string::npos) break;
        size_t close = s.find("```", nl + 1);
        if (close == std::string::npos) break;
        std::string inner = trim(s.substr(nl + 1, close - nl - 1));
        if (parse_whole_object(inner, out)) return out;
        pos = close + 3;
    }

    // first balanced object that parses
    for (size_t start = s.find('{'); start != std::string::npos; start = s.find('{', start + 1)) {
        int depth = 0;
        bool in_str = false, esc = false;
        for (size_t i = start; i < s.size(); ++i) {
            char c = s[i];
            if (in_str) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') in_str = true;
            else if (c == '{') ++depth;
            else if (c == '}') {
                --depth;
                if (depth == 0) {
                    std::string cand = s.substr(start, i - start + 1);
                    try {
                        json j = json::parse(cand);
                        if (j.is_object()) return j;
                    } catch (...) {
                    }
                    break;
                }
            }
        }
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// URL helpers
// ---------------------------------------------------------------------------

std::string url_encode(const std::string& s) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(hex[(c >> 4) & 0xf]);
            out.push_back(hex[c & 0xf]);
        }
    }
    return out;
}

std::string url_decode(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            auto hexv = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            int a = hexv(s[i + 1]), b = hexv(s[i + 2]);
            if (a >= 0 && b >= 0) {
                out.push_back(static_cast<char>((a << 4) | b));
                i += 2;
                continue;
            }
        }
        if (s[i] == '+') out.push_back(' ');
        else out.push_back(s[i]);
    }
    return out;
}

}  // namespace galaxy
