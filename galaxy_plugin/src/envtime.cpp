#include "envtime.hpp"

#include "providers.hpp"

#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <sstream>

namespace galaxy {
namespace envtime {

// ---------------------------------------------------------------------------
// env_kv
// ---------------------------------------------------------------------------

std::optional<json> kv_get(Database& db, const std::string& key) {
    auto row = db.one("SELECT value_json FROM env_kv WHERE key=?", json::array({key}));
    if (!row) return std::nullopt;
    json v = jload(jstr(*row, "value_json", "null"), json(nullptr));
    // jload returns the parsed value; allow objects/arrays/scalars.
    return v;
}

void kv_set(Database& db, const std::string& key, const json& value) {
    db.exec("INSERT INTO env_kv(key, value_json, updated_at) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_at=excluded.updated_at",
            json::array({key, jdump(value), now_iso()}));
}

void kv_del(Database& db, const std::string& key) {
    db.exec("DELETE FROM env_kv WHERE key=?", json::array({key}));
}

// ---------------------------------------------------------------------------
// Calendar helpers (proleptic Gregorian; no locale dependency)
// ---------------------------------------------------------------------------

namespace {

int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b;
    int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

int64_t days_from_civil(int y, unsigned m, unsigned d) {
    y -= m <= 2;
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + static_cast<int64_t>(doe) - 719468;
}

void civil_from_days(int64_t z, int& y, unsigned& m, unsigned& d) {
    z += 719468;
    const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe = static_cast<unsigned>(z - era * 146097);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    y = static_cast<int>(yoe) + static_cast<int>(era) * 400;
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    d = doy - (153 * mp + 2) / 5 + 1;
    m = mp + (mp < 10 ? 3 : -9);
    y += (m <= 2);
}

std::string two(int n) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "%02d", n);
    return buf;
}

std::string four(int n) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%04d", n);
    return buf;
}

int to_int(const std::string& s) {
    if (s.empty()) return 0;
    try {
        return std::stoi(s);
    } catch (...) {
        return 0;
    }
}

bool is_leap(int y) { return (y % 4 == 0 && y % 100 != 0) || y % 400 == 0; }

int days_in_month(int y, int m) {
    static const int d[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (m == 2 && is_leap(y)) return 29;
    if (m < 1 || m > 12) return 30;
    return d[m - 1];
}

}  // namespace

int64_t real_now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

LocalTime local_time(int64_t epoch_ms, int offset_min) {
    LocalTime t;
    int64_t local_ms = epoch_ms + static_cast<int64_t>(offset_min) * 60000LL;
    int64_t days = floor_div(local_ms, 86400000LL);
    int64_t rem = local_ms - days * 86400000LL;
    t.days = days;
    t.hour = static_cast<int>(rem / 3600000LL);
    t.minute = static_cast<int>((rem % 3600000LL) / 60000LL);
    unsigned m = 1, d = 1;
    civil_from_days(days, t.year, m, d);
    t.month = static_cast<int>(m);
    t.day = static_cast<int>(d);
    // 1970-01-01 was a Thursday (Monday = 0 -> index 3).
    t.weekday = static_cast<int>(((days + 3) % 7 + 7) % 7);
    t.date = four(t.year) + "-" + two(t.month) + "-" + two(t.day);
    t.hm = two(t.hour) + ":" + two(t.minute);
    t.datetime = t.date + " " + t.hm;
    return t;
}

int64_t local_to_ms(int year, int month, int day, int hour, int minute, int offset_min) {
    int64_t days = days_from_civil(year, static_cast<unsigned>(month), static_cast<unsigned>(day));
    return days * 86400000LL + (static_cast<int64_t>(hour) * 60 + minute) * 60000LL -
           static_cast<int64_t>(offset_min) * 60000LL;
}

bool parse_local(const std::string& text, int offset_min, int64_t& out_ms) {
    std::string s = trim(text);
    if (s.empty()) return false;
    // Accept "YYYY-MM-DD HH:MM", "YYYY-MM-DDTHH:MM" (optional :SS).
    for (char& c : s) {
        if (c == 'T' || c == 't') c = ' ';
    }
    s = replace_all(s, "  ", " ");
    int y = 0, mo = 0, d = 0, hh = 0, mm = 0;
    int consumed = 0;
    if (std::sscanf(s.c_str(), "%d-%d-%d %d:%d%n", &y, &mo, &d, &hh, &mm, &consumed) < 5 || consumed <= 0) {
        return false;
    }
    // Only an optional ":SS" suffix is allowed; reject trailing junk like "10:00xyz".
    std::string rest = trim(s.substr(static_cast<size_t>(consumed)));
    if (!rest.empty()) {
        bool secs_ok = rest.size() == 3 && rest[0] == ':' &&
                       std::isdigit(static_cast<unsigned char>(rest[1])) &&
                       std::isdigit(static_cast<unsigned char>(rest[2]));
        if (!secs_ok) return false;
    }
    if (y < 1970 || y > 2200 || mo < 1 || mo > 12 || d < 1 || d > days_in_month(y, mo) || hh < 0 ||
        hh > 23 || mm < 0 || mm > 59) {
        return false;
    }
    out_ms = local_to_ms(y, mo, d, hh, mm, offset_min);
    return true;
}

std::string weekday_name(int weekday) {
    static const char* names[] = {"周一", "周二", "周三", "周四", "周五", "周六", "周日"};
    if (weekday < 0 || weekday > 6) return "周?";
    return names[weekday];
}

std::string period_name(int hour) {
    if (hour < 5) return "深夜";
    if (hour < 7) return "清晨";
    if (hour < 9) return "早上";
    if (hour < 11) return "上午";
    if (hour < 13) return "中午";
    if (hour < 17) return "下午";
    if (hour < 19) return "傍晚";
    if (hour < 23) return "晚上";
    return "深夜";
}

std::string timezone_label(int offset_min) {
    int abs_min = std::abs(offset_min);
    int hh = abs_min / 60;
    int mm = abs_min % 60;
    if (offset_min == 480) return "北京时间（UTC+08:00）";
    // Always render UTC±HH:MM (UTC-05:00 rather than UTC-05).
    std::string tz = "UTC";
    tz += offset_min < 0 ? "-" : "+";
    tz += two(hh) + ":" + two(mm);
    return tz;
}

std::string local_datetime(int64_t epoch_ms, int offset_min) {
    return local_time(epoch_ms, offset_min).datetime;
}

// ---------------------------------------------------------------------------
// In-world clock
// ---------------------------------------------------------------------------

namespace {

json ensure_clock(Database& db, const Config& cfg) {
    auto st = kv_get(db, "clock");
    if (st && st->is_object() && st->contains("now_ms")) return *st;
    int64_t start_ms = 0;
    std::string source = "system";
    if (!cfg.clock_start.empty() && parse_local(cfg.clock_start, cfg.timezone_offset_min, start_ms)) {
        source = "config";
    } else {
        start_ms = real_now_ms();
    }
    LocalTime lt = local_time(start_ms, cfg.timezone_offset_min);
    json j = {{"now_ms", start_ms}, {"init_ms", start_ms}, {"day0", lt.date},
              {"offset_min", cfg.timezone_offset_min}, {"source", source}, {"initialized_at", now_iso()}};
    kv_set(db, "clock", j);
    return j;
}

}  // namespace

int64_t clock_now_ms(Database& db, const Config& cfg) {
    json st = ensure_clock(db, cfg);
    return jint64(st, "now_ms", real_now_ms());
}

void clock_set_ms(Database& db, const Config& cfg, int64_t ms) {
    json st = ensure_clock(db, cfg);
    st["now_ms"] = ms;
    st["updated_at"] = now_iso();
    kv_set(db, "clock", st);
}

int64_t clock_advance_minutes(Database& db, const Config& cfg, int minutes) {
    json st = ensure_clock(db, cfg);
    if (minutes <= 0) return jint64(st, "now_ms", real_now_ms());
    int64_t next = jint64(st, "now_ms", real_now_ms()) + static_cast<int64_t>(minutes) * 60000LL;
    st["now_ms"] = next;
    st["updated_at"] = now_iso();
    kv_set(db, "clock", st);
    return next;
}

json clock_info(Database& db, const Config& cfg) {
    json st = ensure_clock(db, cfg);
    int64_t now_ms = jint64(st, "now_ms", real_now_ms());
    int offset = jint(st, "offset_min", cfg.timezone_offset_min);
    LocalTime lt = local_time(now_ms, offset);
    int64_t day0_days = 0;
    {
        int y = 0, mo = 0, d = 0;
        std::string day0 = jstr(st, "day0", lt.date);
        if (std::sscanf(day0.c_str(), "%d-%d-%d", &y, &mo, &d) == 3) {
            day0_days = days_from_civil(y, static_cast<unsigned>(mo), static_cast<unsigned>(d));
        } else {
            day0_days = lt.days;
        }
    }
    int day_no = static_cast<int>(lt.days - day0_days) + 1;
    if (day_no < 1) day_no = 1;
    std::string brief = lt.datetime + "（" + weekday_name(lt.weekday) + "，" + period_name(lt.hour) +
                        "；第 " + std::to_string(day_no) + " 天）";
    return json{{"now", lt.datetime},
                {"date", lt.date},
                {"time", lt.hm},
                {"year", lt.year},
                {"month", lt.month},
                {"day_of_month", lt.day},
                {"hour", lt.hour},
                {"minute", lt.minute},
                {"weekday", weekday_name(lt.weekday)},
                {"period", period_name(lt.hour)},
                {"day", day_no},
                {"epoch_ms", now_ms},
                {"offset_min", offset},
                {"timezone", timezone_label(offset)},
                {"source", jstr(st, "source", "system")},
                {"brief", brief}};
}

bool clock_set(Database& db, const Config& cfg, const std::string& datetime) {
    json st = ensure_clock(db, cfg);
    int offset = jint(st, "offset_min", cfg.timezone_offset_min);
    int64_t ms = 0;
    if (!parse_local(datetime, offset, ms)) return false;
    st["now_ms"] = ms;
    st["updated_at"] = now_iso();
    kv_set(db, "clock", st);
    return true;
}

void clock_reset(Database& db) { kv_del(db, "clock"); }

// ---------------------------------------------------------------------------
// Weather (Open-Meteo compatible; network-synced, cached in env_kv)
// ---------------------------------------------------------------------------

namespace {

bool is_thunder_code(int c) { return c == 95 || c == 96 || c == 99; }
bool is_rain_code(int c) {
    return (c >= 51 && c <= 67) || (c >= 80 && c <= 82);
}
bool is_snow_code(int c) { return (c >= 71 && c <= 77) || c == 85 || c == 86; }

std::string wmo_text(int c) {
    switch (c) {
        case 0: return "晴";
        case 1: return "晴间多云";
        case 2: return "多云";
        case 3: return "阴";
        case 45: case 48: return "雾";
        case 51: case 53: case 55: return "毛毛雨";
        case 56: case 57: return "冻毛毛雨";
        case 61: return "小雨";
        case 63: return "中雨";
        case 65: return "大雨";
        case 66: case 67: return "冻雨";
        case 71: case 73: case 75: return "雪";
        case 77: return "雪粒";
        case 80: return "阵雨";
        case 81: case 82: return "强阵雨";
        case 85: case 86: return "阵雪";
        case 95: return "雷阵雨";
        case 96: case 99: return "雷阵雨伴冰雹";
        default: return c < 0 ? "未知" : "多云";
    }
}

double num_or(const json& j, const char* key, double def) {
    if (!j.is_object() || !j.contains(key)) return def;
    const auto& v = j[key];
    if (v.is_number()) return v.get<double>();
    return def;
}

json num_field(const json& j, const char* key) {
    if (!j.is_object() || !j.contains(key)) return nullptr;
    const auto& v = j[key];
    if (v.is_number()) return v;
    return nullptr;
}

std::string round1(double v) {
    std::ostringstream os;
    os << std::fixed;
    os.precision(1);
    os << v;
    std::string s = os.str();
    if (s.size() >= 2 && s.substr(s.size() - 2) == ".0") s = s.substr(0, s.size() - 2);
    return s;
}

std::string weather_url(const Config& cfg) {
    std::string base = cfg.weather_url;
    if (base.empty()) return base;
    std::string cur = "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m";
    std::string daily = "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max";
    std::ostringstream qs;
    // Default stream precision (6) truncates longitudes like 116.4074 → 116.407.
    qs << std::setprecision(8);
    qs << "latitude=" << cfg.weather_lat << "&longitude=" << cfg.weather_lon
       << "&current=" << cur << "&daily=" << daily
       << "&timezone=" << url_encode(cfg.timezone_name.empty() ? std::string("Asia/Shanghai") : cfg.timezone_name)
       << "&forecast_days=1";
    return base + (base.find('?') == std::string::npos ? "?" : "&") + qs.str();
}

json weather_failure(Database& db, const std::string& error) {
    json rec = {{"ok", false}, {"error", utf8_truncate(error, 200)}, {"fetched_at", now_iso()},
                {"fetched_ms", real_now_ms()}};
    kv_set(db, "weather", rec);
    json out = rec;
    out["enabled"] = true;
    out["synced"] = false;
    out["stale"] = false;
    out["description"] = "天气尚未同步（" + utf8_truncate(error, 80) + "）";
    return out;
}

json normalize_weather(const json& rec, bool enabled) {
    if (!enabled) {
        return json{{"enabled", false}, {"synced", false}, {"stale", false},
                    {"note", "天气同步已关闭（GALAXY_WEATHER_ENABLED=0）"},
                    {"description", "天气同步已关闭"}};
    }
    if (!rec.is_object() || !jbool(rec, "ok", false)) {
        json out = rec.is_object() ? rec : json::object();
        out["enabled"] = true;
        out["synced"] = false;
        out["stale"] = false;
        if (!out.contains("error")) out["error"] = "尚未同步";
        std::string err = jstr(out, "error", "未同步");
        // No-cache (never fetched) reads cleanly as "天气尚未同步"; failed fetches
        // keep the diagnostic reason, e.g. "天气尚未同步（HTTP 503）".
        out["description"] = err == "尚未同步" ? std::string("天气尚未同步")
                                               : ("天气尚未同步（" + utf8_truncate(err, 80) + "）");
        return out;
    }
    json out = rec;
    out["enabled"] = true;
    out["synced"] = true;
    out["stale"] = false;
    std::string desc = jstr(out, "city", "本地") + "：" + jstr(out, "condition", "?");
    if (out.contains("temp_min") && out["temp_min"].is_number() && out.contains("temp_max") &&
        out["temp_max"].is_number()) {
        desc += "，" + round1(out["temp_min"].get<double>()) + "~" + round1(out["temp_max"].get<double>()) + "℃";
    }
    if (out.contains("temp_c") && out["temp_c"].is_number()) {
        desc += "，当前 " + round1(out["temp_c"].get<double>()) + "℃";
        if (out.contains("feels_like_c") && out["feels_like_c"].is_number()) {
            desc += "（体感 " + round1(out["feels_like_c"].get<double>()) + "℃）";
        }
    }
    if (out.contains("humidity") && out["humidity"].is_number()) {
        desc += "，湿度 " + round1(out["humidity"].get<double>()) + "%";
    }
    if (out.contains("wind_kmh") && out["wind_kmh"].is_number()) {
        desc += "，风速 " + round1(out["wind_kmh"].get<double>()) + " km/h";
    }
    if (out.contains("precip_prob") && out["precip_prob"].is_number()) {
        desc += "，降水概率 " + round1(out["precip_prob"].get<double>()) + "%";
    }
    if (jbool(out, "thunder", false)) desc += "，有雷电";
    else if (jbool(out, "rain", false)) desc += "，有雨";
    else if (jbool(out, "snow", false)) desc += "，有雪";
    std::string at = jstr(out, "fetched_at", "");
    if (at.size() >= 16) {
        // ISO "YYYY-MM-DDTHH:MM:SSZ" -> display local HH:MM would need conversion;
        // keep it simple: show the sync wall-clock time converted to local.
        int64_t ms = jint64(out, "fetched_ms", 0);
        if (ms > 0) {
            LocalTime lt = local_time(ms, jint(out, "offset_min", 480));
            desc += "（网络同步 " + lt.hm + "）";
        }
    }
    out["description"] = desc;
    return out;
}

}  // namespace

json weather_refresh(Database& db, const Config& cfg) {
    if (!cfg.weather_enabled) return normalize_weather(json::object(), false);
    std::string url = weather_url(cfg);
    if (url.empty()) return weather_failure(db, "weather url is empty");
    HttpResult hr = http_request("GET", url, "", {}, cfg.weather_timeout);
    if (!hr.error.empty()) return weather_failure(db, hr.error);
    if (hr.status < 200 || hr.status >= 300) return weather_failure(db, "HTTP " + std::to_string(hr.status));
    json raw = jload(hr.body, json(nullptr));
    if (!raw.is_object() || !raw.contains("current") || !raw["current"].is_object()) {
        return weather_failure(db, "invalid weather JSON");
    }
    const json& cur = raw["current"];
    int code = static_cast<int>(std::lround(num_or(cur, "weather_code", -1.0)));
    int dcode = code;
    double tmax = 0.0, tmin = 0.0, pprob = 0.0;
    bool has_tmax = false, has_tmin = false, has_pprob = false;
    if (raw.contains("daily") && raw["daily"].is_object()) {
        const json& dy = raw["daily"];
        auto first_is_num = [&](const char* key) -> bool {
            return dy.contains(key) && dy[key].is_array() && !dy[key].empty() && dy[key][0].is_number();
        };
        auto first_num = [&](const char* key, double def) -> double {
            if (!first_is_num(key)) return def;
            return dy[key][0].get<double>();
        };
        if (dy.contains("weather_code") && dy["weather_code"].is_array() && !dy["weather_code"].empty() &&
            dy["weather_code"][0].is_number()) {
            dcode = static_cast<int>(std::lround(dy["weather_code"][0].get<double>()));
        }
        has_tmax = first_is_num("temperature_2m_max");
        has_tmin = first_is_num("temperature_2m_min");
        has_pprob = first_is_num("precipitation_probability_max");
        tmax = first_num("temperature_2m_max", 0.0);
        tmin = first_num("temperature_2m_min", 0.0);
        pprob = first_num("precipitation_probability_max", 0.0);
    }
    bool thunder = is_thunder_code(code) || is_thunder_code(dcode);
    // Thunderstorms are rain-bearing even when the current hour's precipitation
    // field reads 0.0 (thunder cells are intermittent).
    bool rain = thunder || is_rain_code(code) || is_rain_code(dcode) || num_or(cur, "precipitation", 0.0) > 0.0;
    bool snow = is_snow_code(code) || is_snow_code(dcode);
    LocalTime lt = local_time(real_now_ms(), cfg.timezone_offset_min);
    json rec = {
        {"ok", true},
        {"city", cfg.weather_city},
        {"lat", cfg.weather_lat},
        {"lon", cfg.weather_lon},
        {"code", code},
        {"daily_code", dcode},
        {"condition", wmo_text(code)},
        {"daily_condition", wmo_text(dcode)},
        {"temp_c", num_field(cur, "temperature_2m")},
        {"feels_like_c", num_field(cur, "apparent_temperature")},
        {"humidity", num_field(cur, "relative_humidity_2m")},
        {"wind_kmh", num_field(cur, "wind_speed_10m")},
        {"precipitation_mm", num_field(cur, "precipitation")},
        {"precip_prob", has_pprob ? json(pprob) : json(nullptr)},
        {"temp_min", has_tmin ? json(tmin) : json(nullptr)},
        {"temp_max", has_tmax ? json(tmax) : json(nullptr)},
        {"thunder", thunder},
        {"rain", rain},
        {"snow", snow},
        {"current_time", jstr(cur, "time", "")},
        {"timezone", jstr(raw, "timezone", cfg.timezone_name)},
        {"offset_min", cfg.timezone_offset_min},
        {"source", "open-meteo"},
        {"fetched_at", now_iso()},
        {"fetched_ms", real_now_ms()},
        {"fetched_local", lt.datetime},
    };
    (void)pprob;
    kv_set(db, "weather", rec);
    return normalize_weather(rec, true);
}

json weather_info(Database& db, const Config& cfg, bool allow_sync) {
    if (!cfg.weather_enabled) return normalize_weather(json::object(), false);
    auto cached = kv_get(db, "weather");
    int64_t now_real = real_now_ms();
    bool have = cached && cached->is_object() && cached->contains("fetched_ms");
    if (allow_sync) {
        bool stale = false;
        if (!have) {
            stale = true;
        } else {
            bool ok = jbool(*cached, "ok", false);
            // Failed fetches back off 5 minutes (do not block ordinary chat turns
            // every 90s when the network/weather endpoint is unreachable); good
            // data is refreshed after weather_ttl_sec (default 30 min).
            int64_t ttl_ms = (ok ? cfg.weather_ttl_sec : 300) * 1000LL;
            stale = (now_real - jint64(*cached, "fetched_ms", 0)) > ttl_ms;
        }
        // After a stale-cache refresh failure, keep serving the stale-but-real
        // record for a 5-minute backoff window (avoid re-fetching on every turn)
        // instead of immediately degrading to "尚未同步".
        if (stale && jbool(*cached, "ok", false) && cached->contains("failed_ms") &&
            (now_real - jint64(*cached, "failed_ms", 0)) < 300000LL) {
            json out = normalize_weather(*cached, true);
            out["stale"] = true;
            out["error"] = jstr(*cached, "last_error", "");
            return out;
        }
        if (stale) {
            json fresh = weather_refresh(db, cfg);
            // If a refresh failed but we still have a previous good cache, prefer
            // the stale-but-real weather and mark it stale; re-store it (with
            // failed_ms/last_error) so subsequent reads keep the stale weather and
            // back off for 5 minutes.
            if (!jbool(fresh, "synced", false) && have && jbool(*cached, "ok", false)) {
                json keep = normalize_weather(*cached, true);
                keep["stale"] = true;
                keep["failed_ms"] = real_now_ms();
                keep["last_error"] = jstr(fresh, "error", "refresh failed");
                kv_set(db, "weather", keep);
                keep["error"] = keep["last_error"];
                return keep;
            }
            return fresh;
        }
    }
    if (!have) return normalize_weather(json::object(), true);
    json out = normalize_weather(*cached, true);
    if (jbool(*cached, "ok", false)) {
        int64_t ttl_ms = static_cast<int64_t>(cfg.weather_ttl_sec) * 1000LL;
        out["stale"] = (now_real - jint64(*cached, "fetched_ms", 0)) > ttl_ms;
    }
    return out;
}

std::string weather_description(const json& w) { return jstr(w, "description", ""); }

}  // namespace envtime
}  // namespace galaxy
