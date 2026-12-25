#pragma once

// Layered environment: in-world clock (simulated, seeded from real time),
// network-synced daily weather and the generic env_kv store used by the
// maintenance layer (sleep/standby record, today's behavior log, RNG state).
//
// The in-world clock is the time the agent sees in its surroundings context.
// It starts at the real local time on first use (or GALAXY_CLOCK_START), then
// advances with actions, the standby sleep loop (to the next morning or a wake
// event) and explicit /api/maintenance/time calls.

#include "config.hpp"
#include "db.hpp"
#include "util.hpp"

#include <cstdint>
#include <optional>
#include <string>

namespace galaxy {
namespace envtime {

// ---- generic env_kv helpers ------------------------------------------------
std::optional<json> kv_get(Database& db, const std::string& key);
void kv_set(Database& db, const std::string& key, const json& value);
void kv_del(Database& db, const std::string& key);

// ---- calendar / clock ------------------------------------------------------
struct LocalTime {
    int year = 1970;
    int month = 1;
    int day = 1;
    int hour = 0;
    int minute = 0;
    int weekday = 0;  // 0 = Monday .. 6 = Sunday
    int64_t days = 0; // days since 1970-01-01 (local date)
    std::string date;      // YYYY-MM-DD
    std::string hm;        // HH:MM
    std::string datetime;  // YYYY-MM-DD HH:MM
};

LocalTime local_time(int64_t epoch_ms, int offset_min);
int64_t local_to_ms(int year, int month, int day, int hour, int minute, int offset_min);
bool parse_local(const std::string& text, int offset_min, int64_t& out_ms);
std::string weekday_name(int weekday);
std::string period_name(int hour);
std::string timezone_label(int offset_min);

std::string local_datetime(int64_t epoch_ms, int offset_min);
int64_t real_now_ms();

// In-world clock. `clock_now_ms` seeds the clock on first use.
int64_t clock_now_ms(Database& db, const Config& cfg);
void clock_set_ms(Database& db, const Config& cfg, int64_t ms);
int64_t clock_advance_minutes(Database& db, const Config& cfg, int minutes);
json clock_info(Database& db, const Config& cfg);
// Set from "YYYY-MM-DD HH:MM" (local). Returns false on bad input.
bool clock_set(Database& db, const Config& cfg, const std::string& datetime);
void clock_reset(Database& db);

// ---- weather --------------------------------------------------------------
// Network-synced today's weather (Open-Meteo compatible JSON). Cached in
// env_kv; `allow_sync` permits a blocking fetch when the cache is missing/stale.
json weather_info(Database& db, const Config& cfg, bool allow_sync);
json weather_refresh(Database& db, const Config& cfg);
std::string weather_description(const json& w);

}  // namespace envtime
}  // namespace galaxy
