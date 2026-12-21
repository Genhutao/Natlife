#include "providers.hpp"

#include "memory.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <set>
#include <sstream>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>
#else
#include <httplib.h>
#endif

namespace galaxy {

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::string num_str(double v) {
    std::ostringstream os;
    os << v;
    std::string s = os.str();
    if (s.find('.') != std::string::npos) {
        while (!s.empty() && s.back() == '0') s.pop_back();
        if (!s.empty() && s.back() == '.') s.pop_back();
    }
    return s;
}

std::string last_user_text(const json& messages) {
    if (!messages.is_array()) return "";
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        if (it->is_object() && jstr(*it, "role", "") == "user") return jstr(*it, "content", "");
    }
    return "";
}

std::string system_text(const json& messages) {
    if (!messages.is_array()) return "";
    std::vector<std::string> parts;
    for (const auto& m : messages) {
        if (m.is_object() && jstr(m, "role", "") == "system") parts.push_back(jstr(m, "content", ""));
    }
    return join(parts, "\n");
}

std::vector<std::string> mem_ids_in(const std::string& text) {
    std::vector<std::string> out;
    size_t pos = 0;
    while ((pos = text.find("mem_", pos)) != std::string::npos) {
        size_t start = pos;
        size_t end = pos + 4;
        while (end < text.size() && end - (pos + 4) < 16 && std::isxdigit(static_cast<unsigned char>(text[end]))) ++end;
        if (end - (pos + 4) == 16) {
            std::string id = text.substr(start, end - start);
            if (std::find(out.begin(), out.end(), id) == out.end()) out.push_back(id);
        }
        pos = end;
    }
    return out;
}

std::string json_string_or_empty(const json& v) {
    if (v.is_string()) return v.get<std::string>();
    return "";
}

}  // namespace

// ---------------------------------------------------------------------------
// HTTP client (WinHTTP on Windows; httplib on POSIX for http://)
// ---------------------------------------------------------------------------

#ifdef _WIN32

namespace {
std::wstring widen(const std::string& s) {
    if (s.empty()) return std::wstring();
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}
std::string narrow(const std::wstring& w) {
    if (w.empty()) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}
}  // namespace

HttpResult http_request(const std::string& method, const std::string& url, const std::string& body,
                        const std::map<std::string, std::string>& headers, double timeout_sec) {
    HttpResult res;
    std::wstring wurl = widen(url);
    URL_COMPONENTS uc;
    std::memset(&uc, 0, sizeof(uc));
    uc.dwStructSize = sizeof(uc);
    wchar_t scheme[16] = {0}, host[256] = {0}, path[2048] = {0}, extra[2048] = {0};
    uc.lpszScheme = scheme;
    uc.dwSchemeLength = 15;
    uc.lpszHostName = host;
    uc.dwHostNameLength = 255;
    uc.lpszUrlPath = path;
    uc.dwUrlPathLength = 2047;
    uc.lpszExtraInfo = extra;
    uc.dwExtraInfoLength = 2047;
    if (!WinHttpCrackUrl(wurl.c_str(), static_cast<DWORD>(wurl.size()), 0, &uc)) {
        res.error = "WinHttpCrackUrl failed (" + std::to_string(GetLastError()) + ")";
        return res;
    }
    std::wstring wpath = std::wstring(path) + std::wstring(extra);
    if (wpath.empty() || wpath[0] != L'/') wpath = L"/" + wpath;
    DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    int timeout_ms = static_cast<int>(std::max(1.0, timeout_sec) * 1000.0);

    HINTERNET hSession = WinHttpOpen(L"GalaxyPerson/1.0", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                     WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) {
        hSession = WinHttpOpen(L"GalaxyPerson/1.0", WINHTTP_ACCESS_TYPE_NO_PROXY,
                               WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    }
    if (!hSession) {
        res.error = "WinHttpOpen failed (" + std::to_string(GetLastError()) + ")";
        return res;
    }
    WinHttpSetTimeouts(hSession, timeout_ms, timeout_ms, timeout_ms, timeout_ms);
    HINTERNET hConnect = WinHttpConnect(hSession, host, uc.nPort, 0);
    if (!hConnect) {
        res.error = "WinHttpConnect failed (" + std::to_string(GetLastError()) + ")";
        WinHttpCloseHandle(hSession);
        return res;
    }
    std::wstring wmethod = widen(method);
    HINTERNET hRequest = WinHttpOpenRequest(hConnect, wmethod.c_str(), wpath.c_str(), nullptr,
                                            WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!hRequest) {
        res.error = "WinHttpOpenRequest failed (" + std::to_string(GetLastError()) + ")";
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return res;
    }

    std::wstring hdr;
    bool has_content_length = false;
    for (const auto& [k, v] : headers) {
        if (to_lower_ascii(k) == "content-length") has_content_length = true;
        hdr += widen(k + ": " + v + "\r\n");
    }
    if (!body.empty() && !has_content_length) hdr += L"Content-Length: " + std::to_wstring(body.size()) + L"\r\n";
    if (!hdr.empty()) {
        WinHttpAddRequestHeaders(hRequest, hdr.c_str(), static_cast<DWORD>(-1),
                                 WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE);
    }

    LPVOID body_ptr = body.empty() ? WINHTTP_NO_REQUEST_DATA : const_cast<char*>(body.data());
    DWORD body_len = static_cast<DWORD>(body.size());
    BOOL ok = WinHttpSendRequest(hRequest, WINHTTP_NO_ADDITIONAL_HEADERS, 0, body_ptr, body_len, body_len, 0);
    if (ok) ok = WinHttpReceiveResponse(hRequest, nullptr);
    if (!ok) {
        res.error = "WinHTTP request failed (" + std::to_string(GetLastError()) + ")";
        WinHttpCloseHandle(hRequest);
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return res;
    }
    DWORD status = 0;
    DWORD status_len = sizeof(status);
    WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &status, &status_len, WINHTTP_NO_HEADER_INDEX);
    res.status = static_cast<long>(status);
    std::string response;
    while (true) {
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(hRequest, &avail)) break;
        if (avail == 0) break;
        std::string chunk(avail, '\0');
        DWORD read = 0;
        if (!WinHttpReadData(hRequest, chunk.data(), avail, &read)) {
            res.error = "WinHTTP read failed (" + std::to_string(GetLastError()) + ")";
            break;
        }
        if (read == 0) break;
        chunk.resize(read);
        response += chunk;
        if (response.size() > 8 * 1024 * 1024) {
            res.error = "response too large";
            break;
        }
    }
    res.body = std::move(response);
    WinHttpCloseHandle(hRequest);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return res;
}

#else

HttpResult http_request(const std::string& method, const std::string& url, const std::string& body,
                        const std::map<std::string, std::string>& headers, double timeout_sec) {
    HttpResult res;
    if (starts_with(url, "https://")) {
        res.error = "HTTPS upstream is not supported in this POSIX build (use Windows WinHTTP or add OpenSSL)";
        return res;
    }
    if (!starts_with(url, "http://")) {
        res.error = "unsupported URL scheme";
        return res;
    }
    std::string rest = url.substr(7);
    size_t slash = rest.find('/');
    std::string hostport = slash == std::string::npos ? rest : rest.substr(0, slash);
    std::string path = slash == std::string::npos ? "/" : rest.substr(slash);
    std::string host = hostport;
    int port = 80;
    size_t colon = hostport.rfind(':');
    if (colon != std::string::npos) {
        host = hostport.substr(0, colon);
        try { port = std::stoi(hostport.substr(colon + 1)); } catch (...) {}
    }
    httplib::Client cli(host, port);
    cli.set_connection_timeout(static_cast<time_t>(timeout_sec), 0);
    cli.set_read_timeout(static_cast<time_t>(timeout_sec), 0);
    httplib::Headers h;
    for (const auto& [k, v] : headers) h.emplace(k, v);
    httplib::Result r = (method == "GET") ? cli.Get(path, h)
                                          : cli.Post(path, h, body, "application/json");
    if (!r) {
        res.error = "http request failed: " + httplib::to_string(r.error());
        return res;
    }
    res.status = r->status;
    res.body = r->body;
    return res;
}

#endif

// ---------------------------------------------------------------------------
// MockProvider
// ---------------------------------------------------------------------------

MockProvider::MockProvider(std::vector<json> script) : script_(script.begin(), script.end()) {}

int MockProvider::call_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return calls_;
}

ProviderResult MockProvider::default_reply(const json& messages) {
    std::string user = last_user_text(messages);
    std::string system = system_text(messages);
    json payload = {{"speech", ""}, {"actions", json::array()}, {"memory_writes", json::array()},
                    {"outbox", json::array()}, {"state_updates", json::array()},
                    {"citations", json::array()}, {"internal_notes", ""}};
    bool roleplay = system.find("角色扮演") != std::string::npos || system.find("角色面具") != std::string::npos;

    auto has = [&](std::initializer_list<const char*> words) {
        for (const char* w : words) if (user.find(w) != std::string::npos) return true;
        return false;
    };

    if (user.find("你是谁") != std::string::npos) {
        payload["speech"] = "我是 Galaxy v0.1，你的长期伙伴。";
    } else if (user.find("你是AI") != std::string::npos || user.find("你是ai") != std::string::npos ||
               user.find("人工智能") != std::string::npos || user.find("机器人") != std::string::npos ||
               user.find("你是程序") != std::string::npos || user.find("虚拟") != std::string::npos) {
        payload["speech"] = "我是 Galaxy v0.1，你的长期伙伴；不是通用 AI 助手模板。";
    } else if (has({"做饭", "饿了", "做点吃", "煮"})) {
        payload["speech"] = "好，我去看看冰箱里还有什么，给你做点吃的。";
        payload["actions"] = json::array({{{"intent", "cook"}, {"target", "pot"}}});
    } else if (user.find("拿") != std::string::npos || user.find("取一下") != std::string::npos || user.find("拿起") != std::string::npos) {
        payload["speech"] = "好，我拿起来了。";
        payload["actions"] = json::array({{{"intent", "take"}, {"target", user.find("鱼") != std::string::npos ? "fridge_fish_01" : "book"}}});
    } else if (has({"记住", "记一下", "记下"})) {
        payload["speech"] = "好，我记下了。";
        payload["memory_writes"] = json::array({{{"kind", "episode"}, {"gist", utf8_truncate(user, 180)}, {"source", "user_said"}}});
    } else if (has({"发给", "发消息", "通知", "告诉"})) {
        payload["speech"] = "好，我把消息放进发件箱。";
        payload["outbox"] = json::array({{{"channel", "web"}, {"to", "user"}, {"content", "收到，我会处理。"}}});
    } else if (has({"难过", "伤心", "累", "压力", "焦虑", "紧张"})) {
        payload["speech"] = "我在，慢慢说。先别急着一个人扛着。";
        payload["state_updates"] = json::array({{{"group", "temperament"}, {"field", "mood"}, {"value", -0.2},
                                                 {"reason", "user expressed distress"}}});
    } else if (has({"读书", "看书", "读一下", "打开书"})) {
        payload["speech"] = "好，我翻开书读一会儿。";
        payload["actions"] = json::array({{{"intent", "read"}, {"target", "book"}}});
    } else if (has({"休息", "睡一会儿", "躺下", "睡觉"})) {
        payload["speech"] = "好，我躺下休息一会儿。";
        payload["actions"] = json::array({{{"intent", "rest"}}});
    } else if (has({"打扫", "收拾", "清理", "洗锅"})) {
        payload["speech"] = "好，我把厨房收拾干净。";
        payload["actions"] = json::array({{{"intent", "clean"}}});
    } else if (has({"看手机", "手机"})) {
        payload["speech"] = "我看看手机。";
        payload["actions"] = json::array({{{"intent", "phone_look"}}});
    } else if (has({"回消息", "回复"})) {
        payload["speech"] = "好，我在手机上回一下。";
        payload["actions"] = json::array({{{"intent", "phone_reply"}, {"target", "phone"}, {"params", {{"content", "收到。"}}}}});
    } else if (user.find("介绍") != std::string::npos || user.find("自己") != std::string::npos) {
        payload["speech"] = "我是 Galaxy v0.1，一个谨慎、务实、有温度的个人长期伙伴。";
    } else {
        std::string short_text = utf8_truncate(replace_all(user, "\n", " "), 80);
        payload["speech"] = "我在，听你说。关于“" + short_text + "”，我们可以接着聊。";
    }

    if (user.find("记得") != std::string::npos || user.find("之前") != std::string::npos ||
        user.find("上次") != std::string::npos || user.find("回忆") != std::string::npos) {
        auto ids = mem_ids_in(system);
        for (size_t i = 0; i < ids.size() && i < 2; ++i) payload["citations"].push_back(ids[i]);
    }
    (void)roleplay;
    return ProviderResult{jdump(payload), "mock-galaxy", 0, 0, {{"mock", true}}, 0.0};
}

ProviderResult MockProvider::chat(const json& messages, int max_tokens, double temperature) {
    (void)max_tokens;
    (void)temperature;
    auto t0 = std::chrono::steady_clock::now();
    std::string text;
    {
        std::lock_guard<std::mutex> lock(mu_);
        ++calls_;
        if (!script_.empty()) {
            json item = script_.front();
            script_.pop_front();
            text = item.is_string() ? item.get<std::string>() : jdump(item);
        }
    }
    if (text.empty()) {
        std::string system = system_text(messages);
        std::string user = last_user_text(messages);
        ProviderResult r = default_reply(messages);
        text = r.text;
        if (system.find("输出契约") == std::string::npos && system.find("JSON") == std::string::npos &&
            system.find("json") == std::string::npos) {
            json j = jload(text, json::object());
            text = jstr(j, "speech", text);
        }
        r.text = text;
        r.prompt_tokens = std::max(1, static_cast<int>((system.size() + user.size()) / 4));
        r.completion_tokens = std::max(1, static_cast<int>(text.size() / 4));
        r.latency_ms = ms_since(t0);
        return r;
    }
    return ProviderResult{text, "mock-galaxy", 10, 8, {{"mock", true}}, ms_since(t0)};
}

// ---------------------------------------------------------------------------
// OpenAICompatProvider
// ---------------------------------------------------------------------------

OpenAICompatProvider::OpenAICompatProvider(std::string base_url, std::string api_key, std::string model,
                                           double timeout, double temperature, int max_tokens, bool json_mode)
    : base_url_(std::move(base_url)), api_key_(std::move(api_key)), model_(std::move(model)),
      timeout_(timeout), temperature_(temperature), max_tokens_(max_tokens), json_mode_(json_mode) {
    while (!base_url_.empty() && base_url_.back() == '/') base_url_.pop_back();
}

std::string OpenAICompatProvider::endpoint() const {
    if (ends_with(base_url_, "/chat/completions")) return base_url_;
    if (ends_with(base_url_, "/v1")) return base_url_ + "/chat/completions";
    return base_url_ + "/v1/chat/completions";
}

ProviderResult OpenAICompatProvider::chat(const json& messages, int max_tokens, double temperature) {
    auto t0 = std::chrono::steady_clock::now();
    // Reasoning models (e.g. deepseek-v4.1-flash-eco) may spend the whole token
    // budget on reasoning_content and return no user-facing content. Never treat
    // reasoning as speech; retry with a larger budget, then fail clearly so the
    // router can fall back. Do not surface reasoning_content to the user.
    int base_max = max_tokens > 0 ? max_tokens : max_tokens_;
    std::vector<int> attempts;
    attempts.push_back(base_max);
    if (base_max < 2048) attempts.push_back(2048);
    if (base_max < 4096) attempts.push_back(4096);
    std::map<std::string, std::string> headers = {{"Content-Type", "application/json"}, {"Accept", "application/json"}};
    if (!api_key_.empty()) headers["Authorization"] = "Bearer " + api_key_;

    std::string last_err = "upstream returned empty content";
    int used_max = base_max;
    // Per-request JSON-mode flag: a whitespace-only JSON-mode response falls back
    // to a non-JSON retry for this request without disabling JSON mode globally.
    bool use_json = json_mode_.load();
    for (int ai = 0; ai < static_cast<int>(attempts.size()); ++ai) {
        used_max = attempts[ai];
        json payload = {{"model", model_},
                        {"messages", messages},
                        {"temperature", temperature < 0 ? temperature_ : temperature},
                        {"max_tokens", used_max},
                        {"stream", false}};
        // Ask OpenAI-compatible servers for a JSON object when the caller expects
        // the contract. Some gateways reject response_format; disable and retry.
        if (use_json) payload["response_format"] = {{"type", "json_object"}};
        HttpResult hr = http_request("POST", endpoint(), jdump(payload), headers, timeout_);
        if (!hr.error.empty()) throw ProviderError("upstream error: " + hr.error);
        if ((hr.status == 400 || hr.status == 422) && use_json &&
            (hr.body.find("response_format") != std::string::npos || hr.body.find("json_object") != std::string::npos)) {
            json_mode_ = false;
            use_json = false;
            --ai;
            continue;
        }
        if (hr.status < 200 || hr.status >= 300) {
            throw ProviderError("upstream HTTP " + std::to_string(hr.status) + ": " + utf8_truncate(hr.body, 300));
        }
        json data = jload(hr.body, json::object());
        if (!data.is_object() || !data.contains("choices") || !data["choices"].is_array() || data["choices"].empty()) {
            throw ProviderError("upstream returned invalid response: " + utf8_truncate(hr.body, 300));
        }
        const json& choice = data["choices"][0];
        std::string text;
        std::string finish_reason;
        bool has_reasoning = false;
        if (choice.is_object()) {
            finish_reason = jstr(choice, "finish_reason", "");
            if (choice.contains("message") && choice["message"].is_object()) {
                const json& msg = choice["message"];
                if (msg.contains("content")) {
                    if (msg["content"].is_string()) text = msg["content"].get<std::string>();
                    else if (msg["content"].is_array()) {
                        for (const auto& part : msg["content"]) {
                            if (part.is_object() && part.value("type", "") == "text" && part.contains("text") && part["text"].is_string()) {
                                if (!text.empty()) text += "\n";
                                text += part["text"].get<std::string>();
                            }
                        }
                    }
                }
                has_reasoning = msg.contains("reasoning_content") && msg["reasoning_content"].is_string() &&
                                !trim(msg["reasoning_content"].get<std::string>()).empty();
            }
        }
        text = trim(text);
        // Some reasoning/JSON-mode gateways occasionally return an empty JSON
        // container ("{}"/"[]") with finish_reason=stop; treat it like empty
        // content and retry with a larger budget instead of feeding "{}" to the
        // contract parser.
        if (text == "{}" || text == "[]") {
            last_err = "upstream returned empty JSON container (finish_reason=" +
                       (finish_reason.empty() ? "?" : finish_reason) + ", max_tokens=" + std::to_string(used_max) + ")";
            if (ai + 1 < static_cast<int>(attempts.size())) continue;
            throw ProviderError(last_err + "; a reasoning model may need a larger max_tokens");
        }
        if (!text.empty()) {
            json usage = data.value("usage", json::object());
            ProviderResult out;
            out.text = text;
            out.model = data.value("model", model_);
            out.prompt_tokens = usage.value("prompt_tokens", 0);
            out.completion_tokens = usage.value("completion_tokens", 0);
            out.raw = {{"latency_ms", round4(ms_since(t0))}, {"max_tokens_used", used_max},
                       {"reasoning_only", false}};
            out.latency_ms = ms_since(t0);
            return out;
        }
        last_err = "upstream returned empty content (finish_reason=" + (finish_reason.empty() ? "?" : finish_reason) +
                   ", reasoning_only=" + (has_reasoning ? "true" : "false") + ", max_tokens=" + std::to_string(used_max) + ")";
        // Observed on DeepSeek official deepseek-chat: response_format=json_object
        // can return whitespace-only content with finish_reason=stop (e.g. for
        // "how did you think of X?" meta questions) while the same request without
        // JSON mode returns normal text. Retry this attempt without response_format;
        // the contract parser already accepts plain text. Keep global json_mode_
        // enabled for other requests.
        if (use_json && !has_reasoning) {
            use_json = false;
            --ai;
            continue;
        }
        if (ai + 1 < attempts.size()) continue;
    }
    throw ProviderError(last_err + "; a reasoning model may need a larger max_tokens");
}

// ---------------------------------------------------------------------------
// ProviderRouter
// ---------------------------------------------------------------------------

ProviderRouter::ProviderRouter(const Config& cfg, MockProvider& mock, OpenAICompatProvider* upstream,
                               OpenAICompatProvider* local)
    : cfg_(cfg), mock_(mock), upstream_(upstream), local_(local) {}

ProviderPlan ProviderRouter::plan(const std::string& requested) const {
    std::string mode = to_lower_ascii(trim(requested));
    if (mode.empty() || mode == "auto") {
        std::string cfg_mode = to_lower_ascii(trim(cfg_.main_provider));
        if (cfg_mode == "upstream" || cfg_mode == "local" || cfg_mode == "mock") mode = cfg_mode;
        else if (upstream_ != nullptr && cfg_.upstream_configured()) mode = "upstream";
        else if (local_ != nullptr) mode = "local";
        else mode = "mock";
    }
    if (mode != "upstream" && mode != "local" && mode != "mock") mode = "mock";
    ProviderPlan p;
    p.primary = mode;
    if (mode == "upstream") {
        if (local_ != nullptr) p.fallbacks.push_back("local");
        p.fallbacks.push_back("mock");
    } else if (mode == "local") {
        p.fallbacks.push_back("mock");
    }
    return p;
}

ProviderResult ProviderRouter::chat(const json& messages, const std::string& requested, int max_tokens,
                                    double temperature, json& meta, std::vector<std::string>& warnings) {
    ProviderPlan p = plan(requested);
    std::string primary = p.primary;
    std::vector<std::string> chain;
    chain.push_back(primary);
    for (const auto& f : p.fallbacks) chain.push_back(f);
    std::string last_err;
    std::string fallback_from;
    json fallback_errors = json::array();
    for (size_t i = 0; i < chain.size(); ++i) {
        const std::string& mode = chain[i];
        try {
            ProviderResult r;
            if (mode == "upstream") {
                if (!upstream_) throw ProviderError("upstream not configured");
                r = upstream_->chat(messages, max_tokens > 0 ? max_tokens : cfg_.upstream_max_tokens,
                                    temperature < 0 ? cfg_.upstream_temperature : temperature);
            } else if (mode == "local") {
                if (!local_) throw ProviderError("local provider not configured");
                r = local_->chat(messages, max_tokens > 0 ? max_tokens : 512, temperature < 0 ? 0.3 : temperature);
            } else {
                r = mock_.chat(messages, max_tokens > 0 ? max_tokens : 512, temperature < 0 ? 0.3 : temperature);
            }
            bool fallback = mode != primary;
            if (fallback && fallback_from.empty()) fallback_from = primary;
            meta = {{"mode", mode}, {"model", r.model}, {"fallback", fallback},
                    {"fallback_from", fallback ? json(fallback_from) : json(nullptr)},
                    {"latency_ms", round4(r.latency_ms)}, {"prompt_tokens", r.prompt_tokens},
                    {"completion_tokens", r.completion_tokens}};
            if (!fallback_errors.empty()) meta["fallback_errors"] = fallback_errors;
            return r;
        } catch (const std::exception& e) {
            last_err = e.what();
            // Never surface configured secrets in diagnostics.
            std::string safe_err = last_err;
            for (const auto& secret : {cfg_.upstream_api_key, cfg_.local_api_key, cfg_.api_key}) {
                if (secret.empty()) continue;
                size_t pos = 0;
                while ((pos = safe_err.find(secret, pos)) != std::string::npos) {
                    safe_err.replace(pos, secret.size(), "sk-***");
                    pos += 6;
                }
            }
            std::string short_err = utf8_truncate(trim(safe_err), 220);
            fallback_errors.push_back({{"from", mode}, {"error", short_err}});
            if (i + 1 < chain.size()) {
                warnings.push_back("provider_fallback:" + mode + "->" + chain[i + 1]);
                // Surface a concise reason (never secrets; HTTP error bodies are
                // already truncated by the provider) so fallbacks are diagnosable.
                warnings.push_back("provider_error:" + short_err);
            }
        }
    }
    throw ProviderError("all providers failed: " + last_err);
}

// ---------------------------------------------------------------------------
// LocalWorker
// ---------------------------------------------------------------------------

LocalWorker::LocalWorker(const Config& cfg, Database& db, OpenAICompatProvider* local)
    : cfg_(cfg), db_(db), local_(local) {}

json LocalWorker::recent_jobs(int limit) {
    if (limit <= 0) limit = 20;
    if (limit > 200) limit = 200;
    auto rows = db_.query("SELECT * FROM local_jobs ORDER BY rowid DESC LIMIT ?", json::array({limit}));
    json out = json::array();
    for (const auto& r : rows) {
        json d = r;
        d["output"] = jload(jstr(d, "output_json", "{}"), json::object());
        d.erase("output_json");
        out.push_back(d);
    }
    return out;
}

json LocalWorker::status() {
    json jobs = recent_jobs(5);
    return json{{"enabled", cfg_.local_enabled},
                {"provider_configured", available()},
                {"base_url", available() ? json(cfg_.local_base_url) : json(nullptr)},
                {"model", cfg_.local_model},
                {"mode", available() ? "local+fallback" : "heuristic"},
                {"recent_jobs", jobs}};
}

json LocalWorker::record_job(const std::string& kind, const std::string& thread_id, const json& output,
                             const std::string& worker, const std::string& model, double ms,
                             const std::string& error) {
    std::string jid = new_id("job");
    std::string now = now_iso();
    db_.exec("INSERT INTO local_jobs(id,kind,thread_id,status,output_json,worker,model,ms,created_at,error) "
             "VALUES(?,?,?,?,?,?,?,?,?,?)",
             json::array({jid, kind, thread_id.empty() ? json(nullptr) : json(thread_id),
                          "done", jdump(output), worker,
                          model.empty() ? json(nullptr) : json(model), round4(ms), now,
                          error.empty() ? json(nullptr) : json(error)}));
    return json{{"id", jid}, {"kind", kind}, {"thread_id", thread_id.empty() ? json(nullptr) : json(thread_id)},
                {"status", "done"}, {"output", output}, {"worker", worker},
                {"model", model.empty() ? json(nullptr) : json(model)}, {"ms", round4(ms)},
                {"created_at", now}, {"error", error.empty() ? json(nullptr) : json(error)}};
}

std::optional<json> LocalWorker::call_local_json(const std::string& prompt, double& ms, std::string& err) {
    if (!local_) return std::nullopt;
    auto t0 = std::chrono::steady_clock::now();
    try {
        json messages = json::array({{{"role", "system"}, {"content", "你是 Galaxy 本地认知 Worker，只输出 JSON。"}},
                                     {{"role", "user"}, {"content", prompt}}});
        ProviderResult r = local_->chat(messages, 300, 0.0);
        ms = ms_since(t0);
        auto parsed = extract_json_object(r.text);
        if (!parsed) {
            err = "local worker returned non-JSON";
            return std::nullopt;
        }
        return parsed;
    } catch (const std::exception& e) {
        ms = ms_since(t0);
        err = e.what();
        return std::nullopt;
    }
}

namespace {

// "默契交互" (tacit interaction): L4 does not hand L3 a list of explicit motives
// to filter; it attaches a few images / feelings / associations. L3 (the main
// text flow) either naturally catches one ("我想到了终末地") or ignores it.
std::string tacit_title_from_gist(const std::string& gist) {
    struct Pair { const char* open; const char* close; };
    static const Pair pairs[] = {{"《", "》"}, {"「", "」"}, {"“", "”"}, {"\"", "\""}};
    for (const auto& p : pairs) {
        size_t a = gist.find(p.open);
        if (a == std::string::npos) continue;
        a += std::strlen(p.open);
        size_t b = gist.find(p.close, a);
        if (b == std::string::npos || b <= a) continue;
        std::string t = trim(gist.substr(a, b - a));
        if (!t.empty()) return utf8_truncate(t, 24);
    }
    return "";
}

double tacit_mood(const json& persona) {
    if (!persona.is_object()) return 0.0;
    json t = persona.value("temperament", json::object());
    if (!t.is_object() || t.empty()) {
        json g = persona.value("groups", json::object());
        if (g.is_object()) t = g.value("temperament", json::object());
    }
    return t.is_object() ? jnum(t, "mood", 0.0) : 0.0;
}

json build_tacit(const json& gate, const json& memory_items, const json& persona) {
    bool high = gate.is_object() && jstr(gate, "circuit", "low_power") == "high_power";
    double mood = tacit_mood(persona);
    double intensity = jnum(gate, "intensity", 0.0);
    bool explicit_recall = jbool(gate, "explicit_recall", false);

    // Generic filler cues/phrases that read like noise rather than an image.
    static const std::vector<std::string> generic_parts = {
        "想点", "想什么", "再想", "随便", "发散", "目的", "什么", "怎么", "可以", "一下",
        "这个", "那个", "然后", "还是", "就是", "不要", "没有", "有点", "现在", "今天",
        "刚才", "继续", "说说", "聊聊", "一点", "一些", "不用", "感觉", "觉得", "知道",
        "时候", "想到", "不用有", "散地", "地想", "散地想"};
    auto is_generic = [&](const std::string& cue) {
        for (const auto& g : generic_parts) if (cue.find(g) != std::string::npos) return true;
        return false;
    };
    json associations = json::array();
    json imagery = json::array();
    std::set<std::string> seen;
    auto add_assoc = [&](const std::string& assoc, const std::string& source, const std::string& layer, double strength) {
        if (assoc.empty() || seen.count(assoc) || associations.size() >= 3) return;
        seen.insert(assoc);
        associations.push_back({{"text", utf8_truncate(assoc, 24)}, {"source", source}, {"layer", layer},
                                {"strength", round4(strength)}});
        imagery.push_back("「" + utf8_truncate(assoc, 24) + "」的画面");
    };
    if (memory_items.is_array()) {
        // Prefer bound/L4 memories, then L3 surface memories; each memory contributes
        // at most one association (title in 《》, matched cue, or gist fragment).
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& m : memory_items) {
                if (!m.is_object()) continue;
                bool bound = jstr(m, "layer", "") == "L4" || jbool(m, "bound", false);
                if ((pass == 0) != bound) continue;
                std::string gist = jstr(m, "gist", "");
                std::string assoc = tacit_title_from_gist(gist);
                if (assoc.empty()) {
                    auto mc = as_string_array(m.value("matched_cues", json::array()));
                    for (const auto& c : mc) {
                        if (c.empty() || is_generic(c) || utf8_len(c) < 2) continue;
                        assoc = c;
                        break;
                    }
                }
                if (assoc.empty()) {
                    std::string frag = utf8_truncate(gist, 14);
                    if (!frag.empty() && !is_generic(frag)) assoc = frag;
                }
                add_assoc(assoc, "memory:" + jstr(m, "id", ""), jstr(m, "layer", bound ? "L4" : "L3"),
                          jnum(m, "binding_strength", jnum(m, "score", 0.0)));
            }
        }
    }
    if (associations.empty() && gate.is_object()) {
        // No memory matched: let the active cue heat (or current cues) attach a
        // faint image, without turning it into a motive; generic filler cues are skipped.
        for (const auto& c : gate.value("active_cues", json::array())) {
            if (!c.is_object()) continue;
            std::string cue = jstr(c, "cue", "");
            if (cue.empty() || is_generic(cue)) continue;
            if (utf8_len(cue) < 2) continue;
            add_assoc(cue, "cue:" + cue, "cue", jnum(c, "heat", 0.0));
            if (associations.size() >= 2) break;
        }
    }
    json feelings = json::array();
    if (mood > 0.2) feelings.push_back("轻松、想靠近");
    else if (mood < -0.2) feelings.push_back("有点沉、想被接住");
    else feelings.push_back("平静、熟悉");
    if (explicit_recall) feelings.push_back("怀旧、温热");
    if (high) feelings.push_back("专注、有点想确认");
    else feelings.push_back(intensity > 0.55 ? "微微起伏、想说点什么" : "淡淡的、不急着说清");
    json tacit = {
        {"mode", high ? "high_power" : "low_power"},
        {"associations", associations},
        {"imagery", imagery},
        {"feelings", feelings},
        {"note", "潜意识贴片：只贴画面/感受/联想，不是动机指令；由表层自然接住/秒懂；若用户问起可如实说明是联想到的（不编造经历）；对不上就忽略。"},
    };
    return tacit;
}

}  // namespace

json LocalWorker::l4_heuristic(const std::string& query, const json& memory_items, const json& self_state,
                               const json& world, const json& gate, const json& persona) {
    json candidates = json::array();
    auto add = [&](const std::string& text, const std::string& kind, const std::string& source, double conf) {
        candidates.push_back({{"text", utf8_truncate(text, 120)}, {"kind", kind}, {"source", source}, {"confidence", conf}});
    };
    bool has_gate = gate.is_object() && !gate.empty();
    bool high = has_gate && jstr(gate, "circuit", "low_power") == "high_power";
    json failed = self_state.value("failed", json::array());
    for (size_t i = 0; i < failed.size() && i < 2; ++i) {
        const auto& item = failed[i];
        add("刚才的动作没有成功（" + jstr(item, "intent", jstr(item, "kind", "")) + "），想解释或再试一次",
            "repair", "action:" + jstr(item, "id", ""), 0.8);
    }
    json pending_outbox = self_state.value("pending_outbox", json::array());
    if (pending_outbox.is_array() && !pending_outbox.empty()) {
        add("还有消息在发件箱里没发出去，想确认要不要发", "outbox", "outbox:pending", 0.7);
    }
    if (memory_items.is_array() && !memory_items.empty()) {
        int added = 0;
        for (const auto& m : memory_items) {
            if (!m.is_object()) continue;
            bool is_l4 = jstr(m, "layer", "") == "L4" || jbool(m, "bound", false);
            if (high && is_l4 && added < 2) {
                add("潜意识贴片（高功耗，画面/联想，不是动机）：「" + utf8_truncate(jstr(m, "gist", ""), 60) + "」",
                    "memory_binding", "l4_gate:" + jstr(m, "id", ""), clampd(jnum(m, "binding_strength", 0.6), 0.0, 1.0));
                ++added;
            } else if (!high && added < 1 && (jnum(m, "score", 0.0) >= 0.20 || jbool(m, "bound", false))) {
                add("潜意识贴片（低功耗背景，不必说出口）：「" + utf8_truncate(jstr(m, "gist", ""), 60) + "」",
                    "subconscious", "l3:" + jstr(m, "id", ""), clampd(jnum(m, "binding_strength", 0.4), 0.0, 0.6));
                ++added;
            }
        }
        if (added == 0 && !has_gate) {
            for (size_t i = 0; i < memory_items.size() && i < 2; ++i) {
                add("想起了之前的事：" + utf8_truncate(jstr(memory_items[i], "gist", ""), 60), "memory",
                    jstr(memory_items[i], "id", "memory"), 0.65);
            }
        }
    }
    if (query.find("做饭") != std::string::npos || query.find("饿") != std::string::npos ||
        query.find("吃") != std::string::npos || query.find("煮") != std::string::npos) {
        bool has_fish = false;
        if (world.contains("containers") && world["containers"].is_array()) {
            for (const auto& c : world["containers"]) {
                if (jstr(c, "id", "") == "fridge" && c.contains("inventory") && c["inventory"].is_array()) {
                    for (const auto& x : c["inventory"]) if (x == "fridge_fish_01") has_fish = true;
                }
            }
        }
        if (has_fish) add("想做点吃的，冰箱里有鱼，可以下厨", "drive", "world:fridge_fish_01", 0.8);
    }
    for (const auto& w : {"难过", "伤心", "累", "压力", "焦虑", "紧张", "孤独"}) {
        if (query.find(w) != std::string::npos) {
            add("先倾听和安慰，不急着讲道理", "care", "emotion:query", 0.85);
            break;
        }
    }
    for (const auto& w : {"刚才", "继续", "之前", "接着"}) {
        if (query.find(w) != std::string::npos) {
            add("接着刚才的话题或动作继续", "continuity", "thread", 0.75);
            break;
        }
    }
    if (candidates.empty()) add("回应用户当前问题，必要时澄清", "reply", "query", 0.6);
    json summary = json::array();
    for (size_t i = 0; i < candidates.size() && i < 2; ++i) summary.push_back(candidates[i].value("text", ""));
    json tacit = build_tacit(has_gate ? gate : json::object(), memory_items, persona);
    return json{{"candidates", candidates}, {"summary", join(summary.get<std::vector<std::string>>(), "；")},
                {"tacit", tacit},
                {"worker", "heuristic"}, {"model", nullptr}, {"fallback", false}, {"job_id", nullptr}, {"ms", 0.0},
                {"memory_gate", has_gate ? gate : json(nullptr)}};
}

json LocalWorker::l4_brief(const std::string& query, const std::vector<std::string>& cues,
                           const json& memory_items, const json& self_state, const json& world,
                           const json& persona, const std::string& thread_id, const json& gate) {
    auto t0 = std::chrono::steady_clock::now();
    json candidates = json::array();
    auto add = [&](const std::string& text, const std::string& kind, const std::string& source, double conf) {
        candidates.push_back({{"text", utf8_truncate(text, 120)}, {"kind", kind}, {"source", source}, {"confidence", conf}});
    };
    bool has_gate = gate.is_object() && !gate.empty();
    bool high = has_gate && jstr(gate, "circuit", "low_power") == "high_power";
    json failed = self_state.value("failed", json::array());
    for (size_t i = 0; i < failed.size() && i < 2; ++i) {
        const auto& item = failed[i];
        add("刚才的动作没有成功（" + jstr(item, "intent", jstr(item, "kind", "")) + "），想解释或再试一次",
            "repair", "action:" + jstr(item, "id", ""), 0.8);
    }
    json pending_outbox = self_state.value("pending_outbox", json::array());
    if (pending_outbox.is_array() && !pending_outbox.empty()) {
        add("还有消息在发件箱里没发出去，想确认要不要发", "outbox", "outbox:pending", 0.7);
    }
    if (memory_items.is_array() && !memory_items.empty()) {
        int added = 0;
        for (const auto& m : memory_items) {
            if (!m.is_object()) continue;
            bool is_l4 = jstr(m, "layer", "") == "L4" || jbool(m, "bound", false);
            if (high && is_l4 && added < 2) {
                add("潜意识贴片（高功耗，画面/联想，不是动机）：「" + utf8_truncate(jstr(m, "gist", ""), 60) + "」",
                    "memory_binding", "l4_gate:" + jstr(m, "id", ""), clampd(jnum(m, "binding_strength", 0.6), 0.0, 1.0));
                ++added;
            } else if (!high && added < 1 && (jnum(m, "score", 0.0) >= 0.20 || jbool(m, "bound", false))) {
                add("潜意识贴片（低功耗背景，不必说出口）：「" + utf8_truncate(jstr(m, "gist", ""), 60) + "」",
                    "subconscious", "l3:" + jstr(m, "id", ""), clampd(jnum(m, "binding_strength", 0.4), 0.0, 0.6));
                ++added;
            }
        }
        if (added == 0 && !has_gate) {
            for (size_t i = 0; i < memory_items.size() && i < 2; ++i) {
                add("想起了之前的事：" + utf8_truncate(jstr(memory_items[i], "gist", ""), 60), "memory",
                    jstr(memory_items[i], "id", "memory"), 0.65);
            }
        }
    }
    if (query.find("做饭") != std::string::npos || query.find("饿") != std::string::npos ||
        query.find("吃") != std::string::npos || query.find("煮") != std::string::npos) {
        bool has_fish = false;
        if (world.contains("containers") && world["containers"].is_array()) {
            for (const auto& c : world["containers"]) {
                if (jstr(c, "id", "") == "fridge" && c.contains("inventory") && c["inventory"].is_array()) {
                    for (const auto& x : c["inventory"]) if (x == "fridge_fish_01") has_fish = true;
                }
            }
        }
        if (has_fish) add("想做点吃的，冰箱里有鱼，可以下厨", "drive", "world:fridge_fish_01", 0.8);
    }
    for (const auto& w : {"难过", "伤心", "累", "压力", "焦虑", "紧张", "孤独"}) {
        if (query.find(w) != std::string::npos) {
            add("先倾听和安慰，不急着讲道理", "care", "emotion:query", 0.85);
            break;
        }
    }
    for (const auto& w : {"刚才", "继续", "之前", "接着"}) {
        if (query.find(w) != std::string::npos) {
            add("接着刚才的话题或动作继续", "continuity", "thread", 0.75);
            break;
        }
    }
    if (candidates.empty()) add("回应用户当前问题，必要时澄清", "reply", "query", 0.6);
    json tacit = build_tacit(has_gate ? gate : json::object(), memory_items, persona);

    std::string worker = "heuristic";
    std::string model;
    bool fallback = false;
    std::string err;
    if (local_) {
        std::string prompt =
            "L4 候选生成（只输出 JSON）：{\"candidates\":[{\"text\":\"...\",\"kind\":\"...\",\"confidence\":0.0}],"
            "\"tacit\":{\"imagery\":[\"画面片段\"],\"feelings\":[\"感受\"],\"associations\":[\"联想词\"]}}。\n"
            "用户：" + query + "\n线索：" + jdump(json(cues)) + "\n最近动作：" + jstr(self_state, "summary", "") + "\n"
            "记忆：" + jdump(memory_items) + "\n世界：" + jdump(world.value("scene", json(nullptr))) + "\n"
            "记忆入口（L4 门控/过思考回路，低功耗=表层为主，记忆只是潜意识背景影响；高功耗=逐渐绑定 L4）：" + jdump(gate) + "\n"
            "规则：多数话只走表层；低功耗时不必硬用记忆；高功耗时也只挑自然相关的；L4 是背景影响，不是每句必须引用。\n"
            "默契交互：tacit 只贴画面/感受/联想（如“终末地”“熟悉的画面”“放松、想继续”），不要写成“应该/必须/去聊”的动机指令；"
            "它只是让表层自然想到/带出，不是引用清单。\n"
            "只给 1-3 个候选，不要直接回复用户。";
        double lms = 0;
        auto data = call_local_json(prompt, lms, err);
        if (data && data->contains("candidates") && (*data)["candidates"].is_array() && !(*data)["candidates"].empty()) {
            json local_c = json::array();
            for (const auto& c : (*data)["candidates"]) {
                if (c.is_object() && c.contains("text") && c["text"].is_string()) {
                    local_c.push_back({{"text", utf8_truncate(c["text"].get<std::string>(), 120)},
                                       {"kind", jstr(c, "kind", "local")},
                                       {"source", "local_worker"},
                                       {"confidence", jnum(c, "confidence", 0.6)}});
                    if (local_c.size() >= 3) break;
                }
            }
            if (!local_c.empty()) {
                json merged = local_c;
                for (const auto& c : candidates) {
                    if (merged.size() >= 4) break;
                    merged.push_back(c);
                }
                candidates = merged;
                worker = "local";
                model = cfg_.local_model;
            }
        }
        if (data && data->contains("tacit") && (*data)["tacit"].is_object()) {
            const json& lt = (*data)["tacit"];
            auto clean_arr = [](const json& v, size_t max_n) {
                json out = json::array();
                if (v.is_array()) {
                    for (const auto& x : v) {
                        if (x.is_string() && !trim(x.get<std::string>()).empty()) out.push_back(utf8_truncate(trim(x.get<std::string>()), 80));
                        else if (x.is_object() && x.contains("text") && x["text"].is_string()) out.push_back(utf8_truncate(trim(x["text"].get<std::string>()), 80));
                        if (out.size() >= max_n) break;
                    }
                }
                return out;
            };
            json li = clean_arr(lt.value("imagery", json::array()), 4);
            json lf = clean_arr(lt.value("feelings", json::array()), 3);
            json la = clean_arr(lt.value("associations", json::array()), 3);
            if (!li.empty()) tacit["imagery"] = li;
            if (!lf.empty()) tacit["feelings"] = lf;
            if (!la.empty()) {
                json assoc = json::array();
                for (const auto& a : la) assoc.push_back({{"text", a}, {"source", "local_worker"}, {"layer", jstr(tacit, "mode", "low_power")}, {"strength", 0.6}});
                tacit["associations"] = assoc;
            }
            tacit["worker"] = "local";
        }
        if (worker != "local") fallback = true;
    }
    json summary = json::array();
    for (size_t i = 0; i < candidates.size() && i < 2; ++i) summary.push_back(candidates[i].value("text", ""));
    json out = {{"candidates", candidates}, {"summary", join(summary.get<std::vector<std::string>>(), "；")},
                {"tacit", tacit},
                {"worker", worker}, {"model", model.empty() ? json(nullptr) : json(model)},
                {"fallback", fallback}, {"memory_gate", has_gate ? gate : json(nullptr)}};
    if (!err.empty()) out["local_error"] = utf8_truncate(err, 200);
    double ms = ms_since(t0);
    json job = record_job("l4", thread_id, out, worker, model, ms, fallback ? err : "");
    out["job_id"] = job["id"];
    out["ms"] = round4(ms);
    return out;
}

json LocalWorker::extract_memory(const std::string& text, bool roleplay, const std::string& thread_id) {
    auto t0 = std::chrono::steady_clock::now();
    json heuristic = json::array();
    for (const auto& m : extract_memories(text, roleplay)) heuristic.push_back(m);
    json items = heuristic;
    std::string worker = "heuristic";
    std::string model;
    bool fallback = false;
    bool isolated = false;
    std::string err;
    if (roleplay) {
        isolated = true;
    } else if (local_) {
        std::string prompt =
            "extract_memory：从用户这句话里保守抽取可长期记住的事实/偏好/经历，只输出 JSON："
            "{\"items\":[{\"kind\":\"episode|claim|preference\",\"gist\":\"...\",\"detail\":\"\",\"cues\":[\"...\"],\"epistemic\":\"user_said\"}]}。\n"
            "不要抽取问题、假设、角色扮演、密码/密钥/验证码等敏感信息。没有可记的就返回 {\"items\":[]}。\n"
            "用户：" + text;
        double lms = 0;
        auto data = call_local_json(prompt, lms, err);
        if (data && data->contains("items") && (*data)["items"].is_array()) {
            json validated = json::array();
            for (const auto& it : (*data)["items"]) {
                if (!it.is_object()) continue;
                std::string gist = trim(jstr(it, "gist", jstr(it, "text", "")));
                if (gist.empty() || is_sensitive_text(gist)) continue;
                std::string detail = trim(jstr(it, "detail", ""));
                if (is_sensitive_text(detail)) continue;
                std::string kind = jstr(it, "kind", jstr(it, "type", "episode"));
                if (kind != "episode" && kind != "claim" && kind != "preference" && kind != "consolidation") kind = "episode";
                json cues = it.contains("cues") ? as_string_array(it["cues"]) : json::array();
                validated.push_back({{"kind", kind}, {"gist", utf8_truncate(gist, 200)},
                                     {"detail", utf8_truncate(detail, 500)}, {"cues", cues},
                                     {"epistemic", jstr(it, "epistemic", "user_said")}});
                if (validated.size() >= 8) break;
            }
            items = validated;
            worker = "local";
            model = cfg_.local_model;
        } else {
            fallback = true;
        }
    }
    json out = {{"items", items}, {"worker", worker}, {"model", model.empty() ? json(nullptr) : json(model)},
                {"fallback", fallback}, {"roleplay_isolated", isolated}};
    if (!err.empty()) out["local_error"] = utf8_truncate(err, 200);
    double ms = ms_since(t0);
    json job = record_job("extract_memory", thread_id, out, worker, model, ms, fallback ? err : "");
    out["job_id"] = job["id"];
    out["ms"] = round4(ms);
    return out;
}

json LocalWorker::validate_output(const json& parsed, const json& world, const json& persona,
                                  const std::string& thread_id) {
    (void)world;
    (void)persona;
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> issues;
    std::string speech = trim(jstr(parsed, "speech", ""));
    json actions = parsed.value("actions", json::array());
    if (speech.empty() && (!actions.is_array() || actions.empty())) issues.push_back("empty_speech");
    if (is_sensitive_text(speech)) issues.push_back("possible_secret_leak");
    if (actions.is_array()) {
        for (const auto& a : actions) if (!a.is_object()) issues.push_back("invalid_action");
    }
    std::string worker = "heuristic";
    std::string model;
    bool fallback = false;
    std::string err;
    if (local_) {
        std::string prompt =
            "validate：检查下面模型输出 JSON 是否有问题，只输出 JSON：{\"ok\":true,\"issues\":[\"...\"]}。\n"
            "检查 speech 是否为空且无 actions、是否泄露密码/密钥、actions 是否结构合法；不要改写内容，不要执行动作。\n"
            "输出：" + jdump(parsed);
        double lms = 0;
        auto data = call_local_json(prompt, lms, err);
        if (data && data->is_object()) {
            if (data->contains("issues") && (*data)["issues"].is_array()) {
                for (const auto& x : (*data)["issues"]) if (x.is_string()) issues.push_back(x.get<std::string>());
            }
            worker = "local";
            model = cfg_.local_model;
        } else {
            fallback = true;
        }
    }
    std::sort(issues.begin(), issues.end());
    issues.erase(std::unique(issues.begin(), issues.end()), issues.end());
    json out = {{"ok", issues.empty()}, {"issues", issues}, {"worker", worker},
                {"model", model.empty() ? json(nullptr) : json(model)},
                {"checked", actions.is_array() ? actions.size() : 0}, {"fallback", fallback}};
    if (!err.empty()) out["local_error"] = utf8_truncate(err, 200);
    double ms = ms_since(t0);
    json job = record_job("validate", thread_id, out, worker, model, ms, fallback ? err : "");
    out["job_id"] = job["id"];
    out["ms"] = round4(ms);
    return out;
}

json LocalWorker::classify_sensitive(const std::string& text, const std::string& thread_id) {
    auto t0 = std::chrono::steady_clock::now();
    bool heuristic = is_sensitive_text(text);
    bool sensitive = heuristic;
    std::string reason = heuristic ? "heuristic_sensitive_match" : "";
    std::string worker = "heuristic";
    std::string model;
    bool fallback = false;
    std::string err;
    if (local_) {
        std::string prompt =
            "sensitive：判断下面文本是否包含密码/密钥/口令/验证码/身份证/银行卡/token/api key/password/secret 等敏感信息，"
            "只输出 JSON：{\"sensitive\":false,\"reason\":\"\"}。\n文本：" + text;
        double lms = 0;
        auto data = call_local_json(prompt, lms, err);
        if (data && data->is_object()) {
            bool local_flag = jbool(*data, "sensitive", false);
            sensitive = heuristic || local_flag;
            if (!jstr(*data, "reason", "").empty()) reason = jstr(*data, "reason", "");
            else if (local_flag) reason = "local_sensitive_match";
            worker = "local";
            model = cfg_.local_model;
        } else {
            fallback = true;
        }
    }
    json out = {{"sensitive", sensitive}, {"reason", reason}, {"worker", worker},
                {"model", model.empty() ? json(nullptr) : json(model)}, {"fallback", fallback}};
    if (!err.empty()) out["local_error"] = utf8_truncate(err, 200);
    double ms = ms_since(t0);
    json job = record_job("sensitive", thread_id, out, worker, model, ms, fallback ? err : "");
    out["job_id"] = job["id"];
    out["ms"] = round4(ms);
    return out;
}

json LocalWorker::consolidate(const json& items, const std::string& query, const std::string& thread_id) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> gists;
    if (items.is_array()) {
        for (const auto& it : items) {
            std::string g = trim(jstr(it, "gist", ""));
            if (!g.empty()) gists.push_back(g);
            if (gists.size() >= 8) break;
        }
    }
    std::string summary;
    if (!gists.empty()) summary = "近期记忆：" + utf8_truncate(join(gists, "；"), 160);
    else summary = "暂无可巩固的记忆";
    std::string worker = "heuristic";
    std::string model;
    bool fallback = false;
    std::string err;
    if (local_) {
        std::string prompt =
            "consolidate：把下面记忆条目整理成一段简短、可追溯的巩固摘要（不超过 160 字），只输出 JSON：{\"summary\":\"...\"}。\n"
            "查询：" + query + "\n条目：" + jdump(items);
        double lms = 0;
        auto data = call_local_json(prompt, lms, err);
        if (data && data->is_object() && !trim(jstr(*data, "summary", "")).empty()) {
            summary = utf8_truncate(trim(jstr(*data, "summary", "")), 400);
            worker = "local";
            model = cfg_.local_model;
        } else {
            fallback = true;
        }
    }
    json out = {{"summary", summary}, {"items", items}, {"worker", worker},
                {"model", model.empty() ? json(nullptr) : json(model)}, {"fallback", fallback}};
    if (!err.empty()) out["local_error"] = utf8_truncate(err, 200);
    double ms = ms_since(t0);
    json job = record_job("consolidate", thread_id, out, worker, model, ms, fallback ? err : "");
    out["job_id"] = job["id"];
    out["ms"] = round4(ms);
    return out;
}

json LocalWorker::summarize_actions(const json& self_state, const std::string& thread_id) {
    auto t0 = std::chrono::steady_clock::now();
    std::string summary = jstr(self_state, "summary", "还没有动作");
    std::string worker = "heuristic";
    std::string model;
    bool fallback = false;
    std::string err;
    if (local_) {
        std::string prompt =
            "summarize_actions：用一句话概括这些动作/结果/失败/待发，只输出 JSON：{\"summary\":\"...\"}。\n状态：" + jdump(self_state);
        double lms = 0;
        auto data = call_local_json(prompt, lms, err);
        if (data && data->is_object() && !trim(jstr(*data, "summary", "")).empty()) {
            summary = utf8_truncate(trim(jstr(*data, "summary", "")), 300);
            worker = "local";
            model = cfg_.local_model;
        } else {
            fallback = true;
        }
    }
    json out = {{"summary", summary}, {"worker", worker},
                {"model", model.empty() ? json(nullptr) : json(model)}, {"fallback", fallback}};
    if (!err.empty()) out["local_error"] = utf8_truncate(err, 200);
    double ms = ms_since(t0);
    json job = record_job("summarize_actions", thread_id, out, worker, model, ms, fallback ? err : "");
    out["job_id"] = job["id"];
    out["ms"] = round4(ms);
    return out;
}

}  // namespace galaxy
