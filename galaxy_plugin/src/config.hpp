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
    // Default budget raised from 9000 → 11000 to fit the surroundings section
    // (time/weather/sleep/today) and the time/standby rules without trimming the
    // memory evidence section on ordinary turns.
    int prompt_max_chars = 11000;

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
    // In-world clock (simulated; seeded from real time at first use so sleep /
    // standby can advance it), timezone, and network-synced daily weather.
    int timezone_offset_min = 480;  // default Asia/Shanghai (+08:00)
    std::string timezone_name = "Asia/Shanghai";
    std::string clock_start;  // optional "YYYY-MM-DD HH:MM" initial in-world time (tests/replay)
    bool weather_enabled = true;
    std::string weather_url = "https://api.open-meteo.com/v1/forecast";
    double weather_lat = 39.9042;
    double weather_lon = 116.4074;
    std::string weather_city = "北京";
    double weather_timeout = 6.0;
    int weather_ttl_sec = 1800;
    // Maintenance standby loop wake probabilities (0..1) and reproducible seed.
    double standby_thunder_prob = 0.8;
    double standby_message_prob = 0.6;
    double standby_insomnia_prob = 0.12;
    int64_t standby_seed = 0;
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
