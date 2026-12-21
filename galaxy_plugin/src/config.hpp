#pragma once

#include "util.hpp"

#include <string>

namespace galaxy {

struct Config {
    std::string home;
    std::string host = "127.0.0.1";
    int port = 18083;

    std::string upstream_base_url = "https://api.deepseek.com/v1";
    std::string upstream_api_key;
    std::string upstream_model = "deepseek-chat";
    double upstream_timeout = 90.0;
    double upstream_temperature = 0.3;
    // Reasoning models may spend tokens on reasoning_content before content;
    // the provider retries empty-content responses up to 4096, but 2048 is a
    // better default for contract JSON + reasoning.
    int upstream_max_tokens = 2048;

    bool local_enabled = false;
    std::string local_base_url = "http://127.0.0.1:18081/v1";
    std::string local_api_key;
    std::string local_model = "galaxy-v0.1";
    double local_timeout = 20.0;

    bool kb_enabled = false;
    std::string kb_url = "http://127.0.0.1:8765";
    double kb_timeout = 1.5;

    std::string api_key;
    // Browser CORS policy: empty = same-origin only (default; no cross-origin
    // Access-Control-Allow-Origin and cross-origin Origin headers are rejected);
    // "*" = any origin (explicit opt-in); comma-separated list = exact origins only
    // (e.g. the DSH Web origin for the panel's direct fallback).
    std::string cors_origins;
    std::string main_provider = "auto";

    int max_history_turns = 6;
    int max_history_chars = 1600;
    int memory_limit = 5;
    int action_limit = 6;
    int prompt_max_chars = 9000;

    // auto_consolidate is reserved for a future automatic consolidation policy;
    // consolidation is currently explicit via POST /api/memory/consolidate.
    bool auto_consolidate = false;
    // When true (default), roleplay memories/history are isolated from normal
    // turns; when false they participate in normal search/history (explicit opt-out).
    bool strict_roleplay_isolation = true;
    // Layered consciousness/maintenance mode: default off for backward
    // compatibility; enable per request (`layered:true`) or globally with
    // GALAXY_LAYERED_MIND=1. Consciousness outputs thought/doing only; the
    // maintenance layer executes tools and maintains the environment.
    bool layered_mind = false;
    std::string default_thread_kind = "conversation";

    std::string mock_script_path;
    std::string web_dir;
    bool log_requests = false;

    static Config load(const std::string& home_override = "", const std::string& host_override = "",
                       int port_override = 0);
    static std::string default_home();
    static std::string expand_home(const std::string& p);

    std::string data_dir() const;
    std::string db_path() const;
    std::string config_path() const;
    void ensure_dirs() const;
    json to_public() const;
    bool upstream_configured() const { return !upstream_api_key.empty(); }
};

}  // namespace galaxy
