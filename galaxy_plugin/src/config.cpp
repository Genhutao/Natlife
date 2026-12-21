#include "config.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace galaxy {

namespace fs = std::filesystem;

namespace {

std::string env_str(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

bool env_present(const char* name) { return std::getenv(name) != nullptr; }

bool parse_bool(const std::string& v, bool def) {
    std::string s = to_lower_ascii(trim(v));
    if (s.empty()) return def;
    if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
    if (s == "0" || s == "false" || s == "no" || s == "off") return false;
    return def;
}

int parse_int(const std::string& v, int def) {
    try {
        return std::stoi(trim(v));
    } catch (...) {
        return def;
    }
}

double parse_double(const std::string& v, double def) {
    try {
        return std::stod(trim(v));
    } catch (...) {
        return def;
    }
}

}  // namespace

std::string Config::expand_home(const std::string& p) {
    if (p.empty()) return p;
    if (p == "~") {
        const char* home = std::getenv("HOME");
        if (!home) home = std::getenv("USERPROFILE");
        return home ? std::string(home) : p;
    }
    if (p.size() >= 2 && p[0] == '~' && (p[1] == '/' || p[1] == '\\')) {
        const char* home = std::getenv("HOME");
        if (!home) home = std::getenv("USERPROFILE");
        if (home) return std::string(home) + p.substr(1);
    }
    return p;
}

std::string Config::default_home() {
    std::string h = env_str("GALAXY_PLUGIN_HOME");
    if (!h.empty()) return expand_home(h);
    return expand_home("~/.galaxy-person");
}

std::string Config::data_dir() const { return (fs::path(home) / "data").string(); }
std::string Config::db_path() const { return (fs::path(home) / "data" / "person.sqlite3").string(); }
std::string Config::config_path() const { return (fs::path(home) / "config.json").string(); }

void Config::ensure_dirs() const {
    std::error_code ec;
    fs::create_directories(home, ec);
    fs::create_directories(data_dir(), ec);
}

Config Config::load(const std::string& home_override, const std::string& host_override, int port_override) {
    Config c;
    std::string home = !home_override.empty() ? expand_home(home_override) : default_home();
    c.home = home;

    // config.json (if present)
    std::ifstream in((fs::path(home) / "config.json").string(), std::ios::binary);
    if (in) {
        std::ostringstream ss;
        ss << in.rdbuf();
        json j = jload(ss.str(), json::object());
        if (j.is_object()) {
            auto s = [&](const char* key, std::string& target) {
                if (j.contains(key) && j.at(key).is_string()) target = j.at(key).get<std::string>();
            };
            auto b = [&](const char* key, bool& target) {
                if (j.contains(key)) target = jbool(j, key, target);
            };
            auto i = [&](const char* key, int& target) {
                if (j.contains(key)) target = jint(j, key, target);
            };
            auto d = [&](const char* key, double& target) {
                if (j.contains(key)) target = jnum(j, key, target);
            };
            s("host", c.host);
            i("port", c.port);
            s("upstream_base_url", c.upstream_base_url);
            s("upstream_api_key", c.upstream_api_key);
            s("upstream_model", c.upstream_model);
            d("upstream_timeout", c.upstream_timeout);
            d("upstream_temperature", c.upstream_temperature);
            i("upstream_max_tokens", c.upstream_max_tokens);
            b("local_enabled", c.local_enabled);
            s("local_base_url", c.local_base_url);
            s("local_api_key", c.local_api_key);
            s("local_model", c.local_model);
            d("local_timeout", c.local_timeout);
            b("kb_enabled", c.kb_enabled);
            s("kb_url", c.kb_url);
            d("kb_timeout", c.kb_timeout);
            s("api_key", c.api_key);
            s("main_provider", c.main_provider);
            i("max_history_turns", c.max_history_turns);
            i("max_history_chars", c.max_history_chars);
            i("memory_limit", c.memory_limit);
            i("action_limit", c.action_limit);
            i("prompt_max_chars", c.prompt_max_chars);
            b("auto_consolidate", c.auto_consolidate);
            b("strict_roleplay_isolation", c.strict_roleplay_isolation);
            b("layered_mind", c.layered_mind);
            s("cors_origins", c.cors_origins);
            s("default_thread_kind", c.default_thread_kind);
            s("mock_script_path", c.mock_script_path);
            s("web_dir", c.web_dir);
            b("log_requests", c.log_requests);
        }
    }

    // env overrides
    auto env_s = [&](const char* env, std::string& target) {
        if (env_present(env)) target = env_str(env);
    };
    env_s("GALAXY_PLUGIN_HOST", c.host);
    if (env_present("GALAXY_PLUGIN_PORT")) c.port = parse_int(env_str("GALAXY_PLUGIN_PORT"), c.port);
    env_s("GALAXY_UPSTREAM_BASE_URL", c.upstream_base_url);
    env_s("GALAXY_UPSTREAM_API_KEY", c.upstream_api_key);
    env_s("GALAXY_UPSTREAM_MODEL", c.upstream_model);
    if (env_present("GALAXY_UPSTREAM_TIMEOUT")) c.upstream_timeout = parse_double(env_str("GALAXY_UPSTREAM_TIMEOUT"), c.upstream_timeout);
    if (env_present("GALAXY_UPSTREAM_TEMPERATURE")) c.upstream_temperature = parse_double(env_str("GALAXY_UPSTREAM_TEMPERATURE"), c.upstream_temperature);
    if (env_present("GALAXY_UPSTREAM_MAX_TOKENS")) c.upstream_max_tokens = parse_int(env_str("GALAXY_UPSTREAM_MAX_TOKENS"), c.upstream_max_tokens);
    if (env_present("GALAXY_LOCAL_ENABLED")) c.local_enabled = parse_bool(env_str("GALAXY_LOCAL_ENABLED"), c.local_enabled);
    env_s("GALAXY_LOCAL_BASE_URL", c.local_base_url);
    env_s("GALAXY_LOCAL_API_KEY", c.local_api_key);
    env_s("GALAXY_LOCAL_MODEL", c.local_model);
    if (env_present("GALAXY_LOCAL_TIMEOUT")) c.local_timeout = parse_double(env_str("GALAXY_LOCAL_TIMEOUT"), c.local_timeout);
    if (env_present("GALAXY_KB_ENABLED")) c.kb_enabled = parse_bool(env_str("GALAXY_KB_ENABLED"), c.kb_enabled);
    env_s("GALAXY_KB_URL", c.kb_url);
    if (env_present("GALAXY_KB_TIMEOUT")) c.kb_timeout = parse_double(env_str("GALAXY_KB_TIMEOUT"), c.kb_timeout);
    if (env_present("GALAXY_PLUGIN_AUTO_CONSOLIDATE")) c.auto_consolidate = parse_bool(env_str("GALAXY_PLUGIN_AUTO_CONSOLIDATE"), c.auto_consolidate);
    if (env_present("GALAXY_PLUGIN_STRICT_ROLEPLAY_ISOLATION")) c.strict_roleplay_isolation = parse_bool(env_str("GALAXY_PLUGIN_STRICT_ROLEPLAY_ISOLATION"), c.strict_roleplay_isolation);
    if (env_present("GALAXY_LAYERED_MIND")) c.layered_mind = parse_bool(env_str("GALAXY_LAYERED_MIND"), c.layered_mind);
    env_s("GALAXY_PLUGIN_API_KEY", c.api_key);
    env_s("GALAXY_PLUGIN_CORS_ORIGINS", c.cors_origins);
    env_s("GALAXY_MAIN_PROVIDER", c.main_provider);
    if (env_present("GALAXY_PLUGIN_PROMPT_MAX_CHARS")) c.prompt_max_chars = parse_int(env_str("GALAXY_PLUGIN_PROMPT_MAX_CHARS"), c.prompt_max_chars);
    env_s("GALAXY_MOCK_SCRIPT", c.mock_script_path);
    env_s("GALAXY_PLUGIN_WEB_DIR", c.web_dir);
    if (env_present("GALAXY_LOG_REQUESTS")) c.log_requests = parse_bool(env_str("GALAXY_LOG_REQUESTS"), c.log_requests);

    // CLI overrides
    if (!host_override.empty()) c.host = host_override;
    if (port_override > 0) c.port = port_override;

    // sanitize
    if (c.port <= 0 || c.port > 65535) c.port = 18083;
    if (c.upstream_base_url.empty()) c.upstream_base_url = "https://api.deepseek.com/v1";
    if (c.local_base_url.empty()) c.local_base_url = "http://127.0.0.1:18081/v1";
    c.main_provider = to_lower_ascii(trim(c.main_provider));
    if (c.main_provider.empty()) c.main_provider = "auto";
    if (c.max_history_turns < 0) c.max_history_turns = 0;
    if (c.max_history_turns > 30) c.max_history_turns = 30;
    if (c.max_history_chars < 200) c.max_history_chars = 200;
    if (c.memory_limit < 0) c.memory_limit = 0;
    if (c.memory_limit > 20) c.memory_limit = 20;
    if (c.action_limit < 1) c.action_limit = 1;
    if (c.prompt_max_chars < 300) c.prompt_max_chars = 300;
    c.ensure_dirs();
    {
        std::error_code ec;
        if (!fs::is_directory(c.data_dir(), ec)) {
            std::string fallback = (fs::current_path() / ".galaxy-person").string();
            std::cerr << "[galaxy] home '" << c.home << "' is not writable; falling back to '" << fallback << "'\n";
            c.home = fallback;
            c.ensure_dirs();
        }
    }
    return c;
}

json Config::to_public() const {
    json j;
    j["version"] = "1.0.0";
    j["home"] = home;
    j["db_path"] = db_path();
    j["host"] = host;
    j["port"] = port;
    j["upstream"] = {
        {"base_url", upstream_base_url},
        {"model", upstream_model},
        {"api_key_set", !upstream_api_key.empty()},
        {"timeout", upstream_timeout},
        {"temperature", upstream_temperature},
        {"max_tokens", upstream_max_tokens},
    };
    j["local"] = {
        {"enabled", local_enabled},
        {"base_url", local_base_url},
        {"model", local_model},
        {"api_key_set", !local_api_key.empty()},
        {"timeout", local_timeout},
    };
    j["main_provider"] = main_provider;
    j["kb"] = {{"enabled", kb_enabled}, {"url", kb_url}};
    j["max_history_turns"] = max_history_turns;
    j["max_history_chars"] = max_history_chars;
    j["memory_limit"] = memory_limit;
    j["action_limit"] = action_limit;
    j["prompt_max_chars"] = prompt_max_chars;
    j["auto_consolidate"] = auto_consolidate;
    j["strict_roleplay_isolation"] = strict_roleplay_isolation;
    j["layered_mind"] = layered_mind;
    j["api_key_set"] = !api_key.empty();
    j["cors_origins"] = cors_origins;
    return j;
}

}  // namespace galaxy
