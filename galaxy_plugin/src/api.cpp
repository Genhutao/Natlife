#include "api.hpp"

#include "hub.hpp"
#include "httplib.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace galaxy {

namespace {

namespace fs = std::filesystem;

void apply_common_headers(httplib::Response& res) {
    // CORS headers are applied per request in the pre-routing handler (origin
    // allowlist + Host validation); see apply_cors below. Never emit a blanket
    // Access-Control-Allow-Origin: * here.
    res.set_header("X-Content-Type-Options", "nosniff");
    res.set_header("X-Frame-Options", "DENY");
    res.set_header("Referrer-Policy", "no-referrer");
    res.set_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
}

void send_json(httplib::Response& res, int status, const json& body) {
    apply_common_headers(res);
    res.status = status;
    res.set_header("Cache-Control", "no-store");
    res.set_content(jdump(body), "application/json; charset=utf-8");
}

json error_body(int status, const std::string& code, const std::string& message) {
    return json{{"ok", false}, {"error", message}, {"code", code.empty() ? "error" : code}, {"status", status}};
}

void send_api_error(httplib::Response& res, const std::exception& e) {
    int status = 500;
    std::string code = "internal";
    std::string msg = e.what();
    if (auto* ae = dynamic_cast<const ApiError*>(&e)) {
        status = ae->status;
        code = ae->code;
        msg = ae->what();
    } else if (dynamic_cast<const std::invalid_argument*>(&e)) {
        status = 400;
        code = "bad_request";
    }
    send_json(res, status, error_body(status, code, msg));
}

void send_openai_error(httplib::Response& res, int status, const std::string& message, const std::string& code = "") {
    apply_common_headers(res);
    res.status = status;
    res.set_header("Cache-Control", "no-store");
    std::string type = status == 401 ? "authentication_error" : (status >= 500 ? "server_error" : "invalid_request_error");
    json body = {{"error", {{"message", message}, {"type", type}, {"param", nullptr},
                            {"code", code.empty() ? json(nullptr) : json(code)}}}};
    res.set_content(jdump(body), "application/json; charset=utf-8");
}

json parse_body(const httplib::Request& req) {
    std::string b = trim(req.body);
    if (b.empty()) return json::object();
    try {
        json j = json::parse(b);
        if (!j.is_object()) throw ApiError(400, "bad_request", "JSON body must be an object");
        return j;
    } catch (const ApiError&) {
        throw;
    } catch (...) {
        throw ApiError(400, "bad_request", "invalid JSON body");
    }
}

std::string qp(const httplib::Request& req, const char* key, const std::string& def = "") {
    if (req.has_param(key)) return req.get_param_value(key);
    return def;
}

int qint(const httplib::Request& req, const char* key, int def) {
    if (!req.has_param(key)) return def;
    try {
        return std::stoi(trim(req.get_param_value(key)));
    } catch (...) {
        return def;
    }
}

bool qbool(const httplib::Request& req, const char* key, bool def) {
    if (!req.has_param(key)) return def;
    std::string v = to_lower_ascii(trim(req.get_param_value(key)));
    if (v == "1" || v == "true" || v == "yes" || v == "on") return true;
    if (v == "0" || v == "false" || v == "no" || v == "off") return false;
    return def;
}

std::vector<std::string> qcues(const httplib::Request& req, const char* key = "cues") {
    std::vector<std::string> out;
    if (!req.has_param(key)) return out;
    std::string raw = req.get_param_value(key);
    for (const auto& part : split(raw, ',')) {
        std::string s = trim(part);
        if (!s.empty()) out.push_back(s);
    }
    return out;
}

std::string exe_dir() {
#ifdef _WIN32
    char buf[4096];
    DWORD n = GetModuleFileNameA(nullptr, buf, sizeof(buf));
    if (n > 0 && n < sizeof(buf)) {
        std::error_code ec;
        auto p = fs::path(std::string(buf, n)).parent_path();
        return p.string();
    }
#else
    std::error_code ec;
    auto p = fs::read_symlink("/proc/self/exe", ec);
    if (!ec) return p.parent_path().string();
#endif
    return fs::current_path().string();
}

std::string find_web_file(const Config& cfg) {
    std::vector<fs::path> candidates;
    if (!cfg.web_dir.empty()) candidates.push_back(fs::path(cfg.web_dir) / "index.html");
    fs::path exe = exe_dir();
    fs::path cwd = fs::current_path();
    // Prefer the live source tree when launched from the repo (so UI edits are
    // picked up without rebuilding), then the copy beside the executable.
    candidates.push_back(cwd / "galaxy_plugin" / "web" / "index.html");
    candidates.push_back(exe / "web" / "index.html");
    candidates.push_back(cwd / "web" / "index.html");
    candidates.push_back(exe / ".." / "web" / "index.html");
    candidates.push_back(exe / ".." / ".." / "galaxy_plugin" / "web" / "index.html");
    candidates.push_back(exe / ".." / ".." / "web" / "index.html");
    for (const auto& p : candidates) {
        std::error_code ec;
        if (fs::is_regular_file(p, ec)) return p.string();
    }
    return "";
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return "";
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

const char* FALLBACK_HTML = R"HTML(<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>Galaxy Person Hub</title><style>body{background:#0d1117;color:#e6edf3;font-family:system-ui,sans-serif;padding:40px;line-height:1.7}code{background:#161b22;padding:2px 6px;border-radius:4px}a{color:#58a6ff}</style></head>
<body><h1>Galaxy Person Hub</h1><p>独立 Web 面板文件 <code>web/index.html</code> 未找到。</p>
<p>API 仍可使用：<a href="/api/state">/api/state</a> · <a href="/api/events">/api/events</a> · <a href="/api/persona">/api/persona</a> · <a href="/health">/health</a></p>
<p>请确认 <code>galaxy_plugin/web/index.html</code> 存在，或通过 <code>GALAXY_PLUGIN_WEB_DIR</code> 指定目录。</p></body></html>)HTML";

bool auth_ok(const httplib::Request& req, const Config& cfg) {
    if (cfg.api_key.empty()) return true;
    std::string auth = req.get_header_value("Authorization");
    if (auth == "Bearer " + cfg.api_key) return true;
    if (req.get_header_value("X-Galaxy-Key") == cfg.api_key) return true;
    return false;
}

// Human/admin gesture marker for core-persona mutations (confirm/rollback/confirmed
// update/promote). Browser UI and DSH panel send it; DSH model tools never do, so a
// prompt-injected tool call cannot change core identity or roll back the persona.
bool admin_ok(const httplib::Request& req) {
    std::string v = to_lower_ascii(trim(req.get_header_value("X-Galaxy-Admin")));
    return v == "1" || v == "true" || v == "yes";
}

std::string host_without_port(const std::string& raw) {
    std::string h = trim(raw);
    if (h.empty()) return h;
    if (h.front() == '[') {
        size_t end = h.find(']');
        if (end != std::string::npos) return h.substr(0, end + 1);
        return h;
    }
    size_t first = h.find(':');
    if (first != std::string::npos && h.find(':', first + 1) == std::string::npos) return h.substr(0, first);
    return h;
}

bool is_loopback_host(const std::string& h) {
    return h == "127.0.0.1" || h == "localhost" || h == "::1" || h == "[::1]";
}

// True when an Origin header refers to the same origin as the request Host
// (scheme http/https + host[:port], with default-port normalization). Same-origin
// browser requests (e.g. the standalone Web UI's JSON POSTs) are allowed without
// CORS; every other cross-origin request must be explicitly allowlisted.
bool origin_matches_host(const std::string& raw_origin, const httplib::Request& req) {
    std::string o = to_lower_ascii(trim(raw_origin));
    size_t sep = o.find("://");
    if (sep == std::string::npos) return false;
    std::string scheme = o.substr(0, sep);
    if (scheme != "http" && scheme != "https") return false;
    std::string rest = o.substr(sep + 3);
    size_t slash = rest.find('/');
    if (slash != std::string::npos) rest = rest.substr(0, slash);
    if (rest.empty() || rest.find('@') != std::string::npos) return false;
    std::string host = to_lower_ascii(trim(req.get_header_value("Host")));
    if (host.empty()) return false;
    if (rest == host) return true;
    std::string def_port = scheme == "https" ? ":443" : ":80";
    auto has_port = [](const std::string& hp) {
        if (hp.empty()) return false;
        if (hp.front() == '[') return hp.find("]:") != std::string::npos;
        return hp.find(':') != std::string::npos;
    };
    if (!has_port(rest) && rest + def_port == host) return true;
    if (!has_port(host) && host + def_port == rest) return true;
    return false;
}

// Host allowlist: loopback names + the explicitly configured bind host. When bound
// to 0.0.0.0/:: (LAN mode) any Host is accepted; the default 127.0.0.1 bind rejects
// foreign Host headers, which blocks browser DNS-rebinding attacks.
bool host_allowed(const httplib::Request& req, const Config& cfg) {
    std::string raw = trim(req.get_header_value("Host"));
    if (raw.empty()) return true;
    std::string h = host_without_port(to_lower_ascii(raw));
    if (is_loopback_host(h)) return true;
    std::string cfg_host = to_lower_ascii(trim(cfg.host));
    if (cfg_host == "0.0.0.0" || cfg_host == "::" || cfg_host == "[::]") return true;
    if (!cfg_host.empty() && (h == cfg_host || h == "[" + cfg_host + "]")) return true;
    return false;
}

bool origin_allowed(const std::string& origin, const Config& cfg) {
    std::string o = trim(origin);
    if (o.empty()) return false;
    std::string configured = trim(cfg.cors_origins);
    if (configured == "*") return true;
    // Default: same-origin only. The standalone UI is served from the same origin
    // and needs no CORS; any cross-origin browser request is rejected (403) unless
    // its exact origin is explicitly allowlisted (or "*" is set). This also blocks
    // other localhost pages from reading the Hub.
    if (configured.empty()) return false;
    std::string lo = to_lower_ascii(o);
    for (const auto& part : split(configured, ',')) {
        std::string c = to_lower_ascii(trim(part));
        if (!c.empty() && c == lo) return true;
    }
    return false;
}

void apply_cors(const httplib::Request& req, httplib::Response& res, const Config& cfg) {
    std::string origin = trim(req.get_header_value("Origin"));
    // Same-origin requests need no CORS headers; only explicitly allowlisted
    // origins get Access-Control-Allow-Origin.
    if (origin.empty() || !origin_allowed(origin, cfg)) return;
    if (trim(cfg.cors_origins) == "*") {
        res.set_header("Access-Control-Allow-Origin", "*");
    } else {
        res.set_header("Access-Control-Allow-Origin", origin);
        res.set_header("Vary", "Origin");
    }
    res.set_header("Access-Control-Allow-Headers",
                   "Content-Type, Authorization, X-Galaxy-Key, X-Galaxy-Thread, X-Galaxy-Admin");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS");
}

}  // namespace

int run_server(Config cfg) {
    PersonHub hub(cfg);
    httplib::Server svr;
    svr.set_payload_max_length(4 * 1024 * 1024);
    svr.set_read_timeout(90, 0);
    svr.set_write_timeout(90, 0);
    if (cfg.log_requests) {
        svr.set_logger([](const httplib::Request& req, const httplib::Response& res) {
            std::cerr << "[galaxy] " << req.method << " " << req.path << " -> " << res.status << "\n";
        });
    } else {
        svr.set_logger([](const httplib::Request&, const httplib::Response&) {});
    }

    // Request-boundary guards run before routing:
    //   1) Host allowlist (loopback + configured bind host) blocks DNS rebinding.
    //   2) CORS is same-origin only by default (explicit opt-in via
    //      GALAXY_PLUGIN_CORS_ORIGINS=* or an exact origin list); cross-origin
    //      browser requests (including other localhost pages) are rejected 403.
    //   3) OPTIONS preflight handled here; auth still runs inside route handlers
    //      after httplib consumed the body (avoids keep-alive RST races).
    svr.set_pre_routing_handler([&cfg](const httplib::Request& req, httplib::Response& res) {
        if (!host_allowed(req, cfg)) {
            if (starts_with(req.path, "/v1/")) {
                send_openai_error(res, 403, "invalid Host header (loopback/configured host only)", "invalid_host");
            } else {
                send_json(res, 403, error_body(403, "invalid_host", "invalid Host header (loopback/configured host only)"));
            }
            // Reject before route/body handling: close the connection so a POST
            // body cannot desync a keep-alive socket for the next request.
            res.set_header("Connection", "close");
            return httplib::Server::HandlerResponse::Handled;
        }
        // CSRF guard: any browser request carrying an Origin that is neither the
        // request's own origin nor explicitly allowlisted is rejected outright, for
        // every method. This blocks cross-origin "simple" POSTs (text/plain / form /
        // sendBeacon) even though they skip preflight, and blocks other localhost
        // pages from reading the Hub by default.
        std::string origin = trim(req.get_header_value("Origin"));
        if (!origin.empty() && !origin_allowed(origin, cfg) && !origin_matches_host(origin, req)) {
            if (starts_with(req.path, "/v1/")) {
                send_openai_error(res, 403, "cross-origin request rejected (Origin not allowed)", "origin_forbidden");
            } else {
                send_json(res, 403, error_body(403, "origin_forbidden", "cross-origin request rejected (Origin not allowed)"));
            }
            res.set_header("Connection", "close");
            return httplib::Server::HandlerResponse::Handled;
        }
        // State-changing bodies must be JSON. This blocks text/plain / form-based
        // cross-origin "simple requests" (no preflight) from reaching handlers that
        // would otherwise parse a JSON-looking body regardless of Content-Type.
        if (req.method == "POST" || req.method == "PUT" || req.method == "PATCH") {
            std::string ct = to_lower_ascii(trim(req.get_header_value("Content-Type")));
            bool has_body = false;
            std::string cl = trim(req.get_header_value("Content-Length"));
            if (!cl.empty()) {
                try { has_body = std::stoll(cl) > 0; } catch (...) { has_body = true; }
            }
            if (!req.get_header_value("Transfer-Encoding").empty()) has_body = true;
            bool json_ct = ct.find("application/json") != std::string::npos;
            if ((has_body || !ct.empty()) && !json_ct) {
                if (starts_with(req.path, "/v1/")) {
                    send_openai_error(res, 415, "Content-Type must be application/json", "unsupported_media_type");
                } else {
                    send_json(res, 415, error_body(415, "unsupported_media_type", "Content-Type must be application/json"));
                }
                res.set_header("Connection", "close");
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        apply_cors(req, res, cfg);
        if (req.method == "OPTIONS") {
            apply_common_headers(res);
            res.status = 204;
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    svr.set_error_handler([](const httplib::Request& req, httplib::Response& res) {
        if (res.status == 404 || res.status == 405) {
            if (starts_with(req.path, "/v1/")) {
                send_openai_error(res, res.status, res.status == 404 ? "not found" : "method not allowed", "not_found");
            } else if (starts_with(req.path, "/api")) {
                send_json(res, res.status, error_body(res.status, res.status == 404 ? "not_found" : "method_not_allowed",
                                                      res.status == 404 ? "endpoint not found" : "method not allowed"));
            }
        } else if (res.status == 413) {
            // Body exceeded the 4 MiB payload limit; keep the JSON error contract.
            if (starts_with(req.path, "/v1/")) {
                send_openai_error(res, 413, "request body too large (limit 4 MiB)", "payload_too_large");
            } else {
                send_json(res, 413, error_body(413, "payload_too_large", "request body too large (limit 4 MiB)"));
            }
        }
    });

    auto require_auth = [&cfg](const httplib::Request& req, httplib::Response& res) -> bool {
        std::string path = req.path;
        bool protected_path = starts_with(path, "/api/") || path == "/api" || starts_with(path, "/v1/");
        if (!protected_path || auth_ok(req, cfg)) return true;
        if (starts_with(path, "/v1/")) {
            send_openai_error(res, 401, "unauthorized: invalid or missing API key", "unauthorized");
        } else {
            send_json(res, 401, error_body(401, "unauthorized", "unauthorized: invalid or missing API key"));
        }
        return false;
    };
    auto GET = [&svr, &require_auth](const char* pattern, auto fn) {
        svr.Get(pattern, [fn, &require_auth](const httplib::Request& req, httplib::Response& res) {
            if (!require_auth(req, res)) return;
            try {
                fn(req, res);
            } catch (const std::exception& e) {
                send_api_error(res, e);
            }
        });
    };
    auto POST = [&svr, &require_auth](const char* pattern, auto fn) {
        svr.Post(pattern, [fn, &require_auth](const httplib::Request& req, httplib::Response& res) {
            if (!require_auth(req, res)) return;
            try {
                fn(req, res);
            } catch (const std::exception& e) {
                send_api_error(res, e);
            }
        });
    };
    auto DEL = [&svr, &require_auth](const char* pattern, auto fn) {
        svr.Delete(pattern, [fn, &require_auth](const httplib::Request& req, httplib::Response& res) {
            if (!require_auth(req, res)) return;
            try {
                fn(req, res);
            } catch (const std::exception& e) {
                send_api_error(res, e);
            }
        });
    };

    // ---------------- static UI / health ----------------
    auto serve_index = [&cfg](const httplib::Request&, httplib::Response& res) {
        std::string file = find_web_file(cfg);
        std::string html = file.empty() ? std::string(FALLBACK_HTML) : read_file(file);
        if (html.empty()) html = FALLBACK_HTML;
        apply_common_headers(res);
        res.set_header("Cache-Control", "no-store");
        res.set_content(html, "text/html; charset=utf-8");
    };
    GET("/", serve_index);
    GET("/index.html", serve_index);
    GET("/favicon.ico", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;
        res.set_header("Cache-Control", "public, max-age=3600");
    });
    GET("/health", [&hub](const httplib::Request&, httplib::Response& res) { send_json(res, 200, hub.health()); });
    GET("/api", [](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, json{{"ok", true}, {"name", "galaxy-person"}, {"version", "1.0.0"},
                                 {"docs", "galaxy_plugin/API.md"}, {"ui", "/"}});
    });
    GET("/api/config", [&hub](const httplib::Request&, httplib::Response& res) { send_json(res, 200, hub.public_config()); });
    GET("/api/state", [&hub](const httplib::Request&, httplib::Response& res) { send_json(res, 200, hub.state()); });

    // ---------------- events / threads / cues ----------------
    GET("/api/events", [&hub](const httplib::Request& req, httplib::Response& res) {
        EventFilter f;
        f.thread_id = qp(req, "thread_id");
        f.topic = qp(req, "topic");
        f.category = qp(req, "category");
        f.q = qp(req, "q");
        f.limit = qint(req, "limit", 100);
        if (req.has_param("before_seq") && !qp(req, "before_seq").empty()) {
            try {
                f.before_seq = std::stoll(trim(qp(req, "before_seq")));
            } catch (...) {
            }
        }
        send_json(res, 200, hub.events(f));
    });
    GET(R"(/api/events/([^/]+))", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.event_detail(url_decode(req.matches[1].str())));
    });
    GET("/api/threads", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.threads(qint(req, "limit", 50)));
    });
    POST("/api/threads", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.create_thread(parse_body(req)));
    });
    GET(R"(/api/threads/([^/]+))", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.thread_detail(url_decode(req.matches[1].str()), qint(req, "event_limit", 100)));
    });
    POST(R"(/api/threads/([^/]+)/link)", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.link_threads(url_decode(req.matches[1].str()), parse_body(req)));
    });
    POST(R"(/api/threads/([^/]+)/role)", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.set_role(url_decode(req.matches[1].str()), parse_body(req)));
    });
    DEL(R"(/api/threads/([^/]+)/role)", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.clear_role(url_decode(req.matches[1].str())));
    });
    GET("/api/cues", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.cues(qp(req, "thread_id"), qp(req, "q"), qint(req, "limit", 50)));
    });

    // ---------------- persona ----------------
    GET("/api/persona", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.persona(qint(req, "history_limit", 50), qp(req, "proposal_status", "pending"),
                                        qint(req, "proposal_limit", 50), qp(req, "roles")));
    });
    GET("/api/persona/history", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.persona_history(qint(req, "limit", 50)));
    });
    GET("/api/persona/proposals", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.persona_proposals(qp(req, "status", "pending"), qint(req, "limit", 50)));
    });
    POST("/api/persona/propose", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.persona_propose(parse_body(req)));
    });
    // Core-persona mutations require the human/admin gesture header. DSH model
    // tools never send X-Galaxy-Admin, so prompt-injected tool calls can propose
    // changes but cannot confirm/rollback/overwrite core identity or promote roles.
    auto require_human_confirm = [](const httplib::Request& req, const char* what) {
        if (!admin_ok(req)) {
            throw ApiError(403, "admin_confirmation_required",
                           std::string(what) + " requires explicit user confirmation in the Galaxy panel (X-Galaxy-Admin); agent tools cannot perform it");
        }
    };
    POST("/api/persona/update", [&hub, &require_human_confirm](const httplib::Request& req, httplib::Response& res) {
        json body = parse_body(req);
        if (jstr(body, "group", "") == "core" && jbool(body, "confirmed", false)) {
            require_human_confirm(req, "confirmed core persona update");
        }
        send_json(res, 200, hub.persona_update(body));
    });
    POST("/api/persona/confirm", [&hub, &require_human_confirm](const httplib::Request& req, httplib::Response& res) {
        json body = parse_body(req);
        if (jbool(body, "approved", true)) require_human_confirm(req, "approving a persona proposal");
        send_json(res, 200, hub.persona_confirm(body));
    });
    POST("/api/persona/rollback", [&hub, &require_human_confirm](const httplib::Request& req, httplib::Response& res) {
        json body = parse_body(req);
        require_human_confirm(req, "persona rollback");
        send_json(res, 200, hub.persona_rollback(body));
    });
    POST("/api/persona/promote-role", [&hub, &require_human_confirm](const httplib::Request& req, httplib::Response& res) {
        json body = parse_body(req);
        if (jbool(body, "confirmed", false)) require_human_confirm(req, "confirmed long-term role promotion");
        send_json(res, 200, hub.persona_promote_role(body));
    });

    // ---------------- feedback ----------------
    POST("/api/feedback", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.feedback(parse_body(req)));
    });
    GET("/api/feedback", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.feedback_list(qint(req, "limit", 50)));
    });

    // ---------------- world / actions / outbox ----------------
    GET("/api/world", [&hub](const httplib::Request&, httplib::Response& res) { send_json(res, 200, hub.world()); });
    GET("/api/phone", [&hub](const httplib::Request& req, httplib::Response& res) {
        std::string view = to_lower_ascii(qp(req, "view"));
        bool ai_view = view == "ai" || view == "agent";
        send_json(res, 200, hub.phone_inbox(qp(req, "thread_id"), qp(req, "status"), qint(req, "limit", 50), ai_view));
    });
    POST("/api/world/act", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.world_act(parse_body(req)));
    });
    // Layered environment / maintenance layer
    GET("/api/environment", [&hub](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, hub.environment());
    });
    GET("/api/maintenance/tools", [&hub](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, hub.maintenance_tools());
    });
    POST("/api/maintenance/act", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.maintenance_act(parse_body(req)));
    });
    // In-world time (simulated clock) and network-synced weather.
    POST("/api/maintenance/time", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.maintenance_time(parse_body(req)));
    });
    POST("/api/weather/refresh", [&hub](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, hub.weather_refresh());
    });
    GET("/api/actions", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.actions(qp(req, "thread_id"), qint(req, "limit", 50)));
    });
    GET("/api/actions/self-state", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.self_state(qp(req, "thread_id"), qint(req, "limit", 8)));
    });
    POST("/api/actions", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.action_record(parse_body(req)));
    });
    GET("/api/outbox", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.outbox_list(qp(req, "status"), qint(req, "limit", 50)));
    });
    POST("/api/outbox", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.outbox_enqueue(parse_body(req)));
    });
    GET(R"(/api/outbox/([^/]+))", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.outbox_get(url_decode(req.matches[1].str())));
    });
    POST(R"(/api/outbox/([^/]+)/deliver)", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.outbox_deliver(url_decode(req.matches[1].str()), parse_body(req)));
    });

    // ---------------- memory ----------------
    GET("/api/memory", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.memory_list(qp(req, "thread_id"), qbool(req, "include_deleted", false),
                                            qint(req, "limit", 100), qp(req, "kind")));
    });
    POST("/api/memory", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.memory_add(parse_body(req)));
    });
    POST("/api/memory/search", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.memory_search(parse_body(req)));
    });
    GET("/api/memory/search", [&hub](const httplib::Request& req, httplib::Response& res) {
        json body = {{"query", qp(req, "query", qp(req, "q"))}, {"thread_id", qp(req, "thread_id")},
                     {"limit", qint(req, "limit", 5)}, {"allow_roleplay", qbool(req, "allow_roleplay", false)},
                     {"allow_cross_thread", qbool(req, "allow_cross_thread", false)}};
        auto cues = qcues(req);
        if (!cues.empty()) body["cues"] = cues;
        send_json(res, 200, hub.memory_search(body));
    });
    POST("/api/memory/forget", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.memory_forget(parse_body(req)));
    });
    POST("/api/memory/correct", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.memory_correct(parse_body(req)));
    });
    POST("/api/memory/consolidate", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.memory_consolidate(parse_body(req)));
    });

    // ---------------- context / prompts ----------------
    POST("/api/context", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.context(parse_body(req)));
    });
    GET("/api/context", [&hub](const httplib::Request& req, httplib::Response& res) {
        json body = {{"text", qp(req, "text")}, {"thread_id", qp(req, "thread_id")},
                     {"ensure_thread", qbool(req, "ensure_thread", false)},
                     {"allow_roleplay", qbool(req, "allow_roleplay", false)},
                     {"allow_cross_thread", qbool(req, "allow_cross_thread", false)},
                     {"extra_system", qp(req, "extra_system")}};
        if (req.has_param("roleplay")) body["roleplay"] = qbool(req, "roleplay", false);
        if (req.has_param("role")) {
            std::string r = qp(req, "role");
            body["role"] = r.empty() ? json(nullptr) : json(r);
        }
        if (req.has_param("title")) body["title"] = qp(req, "title");
        auto cues = qcues(req);
        if (!cues.empty()) body["cues"] = cues;
        send_json(res, 200, hub.context(body));
    });
    GET("/api/prompts", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.prompts(qint(req, "limit", 20)));
    });
    GET(R"(/api/prompts/([^/]+))", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.prompt_get(url_decode(req.matches[1].str())));
    });

    // ---------------- chat / ingress / dsh / local worker ----------------
    POST("/api/chat", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.chat(parse_body(req)));
    });
    POST(R"(/api/ingress/([^/]+))", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.ingress(url_decode(req.matches[1].str()), parse_body(req)));
    });
    POST(R"(/api/channels/([^/]+))", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.ingress(url_decode(req.matches[1].str()), parse_body(req)));
    });
    GET("/api/channels", [&hub](const httplib::Request&, httplib::Response& res) { send_json(res, 200, hub.channels()); });
    POST("/api/dsh/prepare", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.dsh_prepare(parse_body(req)));
    });
    POST("/api/dsh/observe", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.dsh_observe(parse_body(req)));
    });
    GET("/api/local/worker", [&hub](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, hub.local_worker_status());
    });
    POST("/api/local/worker", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.local_worker_run(parse_body(req)));
    });
    GET("/api/local/jobs", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.local_jobs(qint(req, "limit", 20)));
    });

    // ---------------- concept-map projections + extension hook ----------------
    GET("/api/self-core", [&hub](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, hub.self_core());
    });
    GET("/api/timeline", [&hub](const httplib::Request& req, httplib::Response& res) {
        std::optional<int64_t> before;
        if (req.has_param("before_seq") && !qp(req, "before_seq").empty()) {
            try {
                before = std::stoll(trim(qp(req, "before_seq")));
            } catch (...) {
            }
        }
        std::string view = to_lower_ascii(qp(req, "view"));
        bool ai_view = view == "ai" || view == "agent";
        send_json(res, 200, hub.timeline(qp(req, "thread_id"), qint(req, "limit", 50), before, ai_view));
    });
    GET("/api/world/model", [&hub](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, hub.world_model());
    });
    GET("/api/pulse", [&hub](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, hub.pulse());
    });
    GET("/api/extensions", [&hub](const httplib::Request&, httplib::Response& res) {
        send_json(res, 200, hub.extensions());
    });
    POST("/api/ext/world", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.ext_world(parse_body(req)));
    });
    GET("/api/l4-gate", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.l4_gate_get(qp(req, "thread_id")));
    });
    POST("/api/l4-gate", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.l4_gate_evaluate(parse_body(req)));
    });
    DEL("/api/l4-gate", [&hub](const httplib::Request& req, httplib::Response& res) {
        send_json(res, 200, hub.l4_gate_reset(qp(req, "thread_id")));
    });

    // ---------------- OpenAI-compatible proxy ----------------
    svr.Get("/v1/models", [&require_auth](const httplib::Request& req, httplib::Response& res) {
        if (!require_auth(req, res)) return;
        long long created = 1730000000;
        json body = {{"object", "list"},
                     {"data", json::array({{{"id", "galaxy-v0.1"}, {"object", "model"}, {"created", created}, {"owned_by", "galaxy-person"}},
                                           {{"id", "galaxy-mock"}, {"object", "model"}, {"created", created}, {"owned_by", "galaxy-person"}}})}};
        send_json(res, 200, body);
    });
    svr.Post("/v1/chat/completions", [&hub, &require_auth](const httplib::Request& req, httplib::Response& res) {
        if (!require_auth(req, res)) return;
        try {
            json body = parse_body(req);
            std::string h = req.get_header_value("X-Galaxy-Thread");
            if (!h.empty()) body["_thread_header"] = h;
            OpenAIResult r = hub.v1_chat(body);
            if (r.stream) {
                apply_common_headers(res);
                res.status = 200;
                res.set_header("Cache-Control", "no-cache");
                res.set_header("Connection", "keep-alive");
                res.set_header("X-Accel-Buffering", "no");
                res.set_content(r.sse, "text/event-stream; charset=utf-8");
            } else {
                send_json(res, r.status, r.body);
            }
        } catch (const ApiError& e) {
            send_openai_error(res, e.status, e.what(), e.code);
        } catch (const std::exception& e) {
            send_openai_error(res, 500, e.what(), "internal_error");
        }
    });

    std::string url = "http://" + cfg.host + ":" + std::to_string(cfg.port);
    std::cout << "Galaxy Person Hub (C++ v1.0.0)" << std::endl;
    std::cout << "  URL:      " << url << std::endl;
    std::cout << "  UI:       " << url << "/" << std::endl;
    std::cout << "  API docs: galaxy_plugin/API.md" << std::endl;
    std::cout << "  Home:     " << cfg.home << std::endl;
    std::cout << "  DB:       " << cfg.db_path() << std::endl;
    std::cout << "  Upstream: " << (cfg.upstream_configured() ? "configured (" + cfg.upstream_model + ")" : "mock (no API key)")
              << std::endl;
    std::cout << "  Local:    " << (cfg.local_enabled ? "enabled (" + cfg.local_model + ")" : "disabled (heuristic)")
              << std::endl;
    std::cout << "  Auth:     " << (cfg.api_key.empty() ? "local-only (no API key)" : "API key required") << std::endl;
    std::cout.flush();

    if (!svr.listen(cfg.host, cfg.port)) {
        std::cerr << "failed to listen on " << cfg.host << ":" << cfg.port << std::endl;
        return 1;
    }
    return 0;
}

}  // namespace galaxy
