// Layered mind: environment / maintenance layer.
//
// The consciousness layer (main LLM) has no tools: it only outputs 想 (thought)
// and 做 (doing). This file implements the maintenance layer that owns the
// environment tools:
//   * fixed scene anchors + dynamically registered props (e.g. walking on the
//     road registers road/sidewalk/utility poles/streetlight/crosswalk);
//   * agent position + body state (shoes/face/teeth/door/in_bed/holding/ate);
//   * phone as a simulated real-world device (screen/app/screen lines);
//   * a natural-language `doing` planner → concrete tools;
//   * continuity validation (no "at the door → instantly asleep" jumps): a
//     blocked plan returns a scene description and changes nothing.
//
// Legacy WorldStore remains the compact room simulator used by world_act/DSH
// tools; maintenance delegates world actions to execute_action_locked so the
// action ledger, world_action/world_observed events and phone gating stay
// unified.

#include "hub.hpp"

#include "envtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <set>

namespace galaxy {
namespace {

struct Anchor {
    const char* id;
    const char* name;
    const char* kind;
    const char* location;
};

const std::vector<Anchor>& home_anchors() {
    static const std::vector<Anchor> a = {
        {"door", "门", "door", "door"},
        {"shoe_rack", "鞋柜", "fixture", "door"},
        {"shoes", "鞋", "prop", "door"},
        {"sink", "洗手台", "fixture", "bathroom"},
        {"mirror", "镜子", "fixture", "bathroom"},
        {"toothbrush", "牙刷", "prop", "bathroom"},
        {"towel", "毛巾", "prop", "bathroom"},
        {"dining_table", "餐桌", "furniture", "kitchen"},
        {"bowl", "碗", "prop", "kitchen"},
        {"chopsticks", "筷子", "prop", "kitchen"},
    };
    return a;
}

const std::vector<Anchor>& street_anchors() {
    static const std::vector<Anchor> a = {
        {"road", "路面", "infrastructure", "road"},
        {"sidewalk", "人行道", "infrastructure", "sidewalk"},
        {"utility_pole_1", "电线杆", "infrastructure", "street"},
        {"utility_pole_2", "电线杆", "infrastructure", "street"},
        {"streetlight_1", "路灯", "infrastructure", "street"},
        {"crosswalk", "斑马线", "infrastructure", "street"},
        {"curb", "路缘", "infrastructure", "street"},
    };
    return a;
}

std::string low(const std::string& s) { return to_lower_ascii(trim(s)); }

bool has_any(const std::string& s, std::initializer_list<const char*> keys) {
    for (const char* k : keys) {
        if (s.find(k) != std::string::npos) return true;
    }
    return false;
}

std::string scene_name(const std::string& scene) { return scene == "street" ? "街道" : "家"; }

std::string place_name(const std::string& scene, const std::string& loc) {
    if (scene == "street") {
        if (loc == "road") return "路面";
        if (loc == "sidewalk") return "人行道";
        return "街边";
    }
    if (loc == "room") return "房间";
    if (loc == "desk") return "书桌旁";
    if (loc == "kitchen") return "厨房";
    if (loc == "bedroom") return "卧室";
    if (loc == "door") return "玄关/门口";
    if (loc == "bathroom") return "洗手间";
    return loc.empty() ? "房间" : loc;
}

std::string scene_layout(const std::string& scene) {
    if (scene == "street") {
        return "街道：路面、人行道、电线杆、路灯、斑马线、路缘；沿路固定分布，往返都经过。";
    }
    return "家：玄关（门、鞋柜、鞋）→ 洗手间（洗手台、镜子、牙刷、毛巾）→ 卧室（床）→ 房间（书桌、书、手机）→ 厨房（冰箱、锅、餐桌、碗筷）；固定锚点位置不变。";
}

json body_defaults() {
    return json{{"shoes_on", false}, {"face_washed", false}, {"teeth_brushed", false},
                {"door_open", false}, {"in_bed", false}, {"holding", nullptr}, {"ate", false},
                {"asleep", false}, {"awake_reason", ""}, {"last_tool", ""}, {"updated_at", ""}};
}

void ensure_agent(Database& db) {
    auto row = db.one("SELECT id FROM env_agent WHERE id=1");
    if (row) return;
    db.exec("INSERT OR IGNORE INTO env_agent(id,scene,location,body_json,updated_at) VALUES(1,?,?,?,?)",
            json::array({"home", "room", jdump(body_defaults()), now_iso()}));
}

json load_body(Database& db) {
    json body = body_defaults();
    auto row = db.one("SELECT body_json FROM env_agent WHERE id=1");
    if (row) {
        json b = jload(jstr(*row, "body_json", "{}"), json::object());
        if (b.is_object()) {
            for (auto it = b.begin(); it != b.end(); ++it) body[it.key()] = it.value();
        }
    }
    return body;
}

void save_agent(Database& db, const std::string& scene, const std::string& location, json& body) {
    body["updated_at"] = now_iso();
    db.exec("UPDATE env_agent SET scene=?, location=?, body_json=?, updated_at=? WHERE id=1",
            json::array({scene, location, jdump(body), now_iso()}));
}

json phone_object(Database& db) {
    auto row = db.one("SELECT location, state_json FROM world_objects WHERE id='phone'");
    if (!row) return json{{"location", ""}, {"state", json::object()}};
    json st = jload(jstr(*row, "state_json", "{}"), json::object());
    if (!st.is_object()) st = json::object();
    return json{{"location", jstr(*row, "location", "")}, {"state", st}};
}

void save_phone_state(Database& db, const json& st) {
    db.exec("UPDATE world_objects SET state_json=?, version=version+1, updated_at=? WHERE id='phone'",
            json::array({jdump(st), now_iso()}));
}

std::string phone_screen_label(const json& st) {
    std::string s = jstr(st, "screen", "home");
    if (s == "off" || s == "lock") return "熄屏/锁屏";
    if (s == "on") return "亮屏";
    if (s == "chat") return "聊天";
    if (s == "app") return jstr(st, "app", "应用");
    return "主屏";
}

json phone_dynamic(Database& db, const json& phone, const json& body) {
    bool held = jstr(phone, "location", "") == "held";
    json st = phone.value("state", json::object());
    if (!st.is_object()) st = json::object();
    std::string screen = jstr(st, "screen", "home");
    std::string app = jstr(st, "app", "");
    std::string screen_text = jstr(st, "screen_title", "");
    json lines = json::array();
    int unread = 0;
    int unanswered = 0;
    if (held) {
        unread = static_cast<int>(db.scalar_int("SELECT COUNT(*) AS n FROM phone_messages WHERE status='pending'"));
        unanswered = static_cast<int>(db.scalar_int("SELECT COUNT(*) AS n FROM phone_messages WHERE status='delivered'"));
        if (screen == "chat" || screen == "app") {
            auto rows = db.query("SELECT * FROM phone_messages WHERE status IN ('delivered','pending','replied') ORDER BY rowid DESC LIMIT 4");
            for (const auto& r : rows) {
                std::string sender = jstr(r, "sender", jstr(r, "user_id", "?"));
                lines.push_back("[" + jstr(r, "platform", "?") + "·" + sender + "][" + jstr(r, "status", "") + "] " +
                                utf8_truncate(jstr(r, "content", ""), 60));
            }
            if (screen_text.empty() && !lines.empty()) screen_text = "聊天（" + app + "）";
        }
        if (screen == "home" || screen == "on") {
            screen_text = screen_text.empty() ? "主屏" : screen_text;
            if (lines.empty()) {
                lines = json::array({"QQ", "微信", "相机", "设置"});
            }
        }
    } else {
        if (screen == "off" || screen == "lock") screen_text = "熄屏/锁屏";
        else screen_text = "未拿在手上（看不到屏幕内容）";
    }
    if (screen_text.empty()) screen_text = phone_screen_label(st);
    return json{{"held", held}, {"location", jstr(phone, "location", "")}, {"screen", screen},
                {"app", app}, {"screen_text", screen_text}, {"screen_lines", lines},
                {"unread", unread}, {"unanswered", unanswered},
                {"body_phone_screen", jstr(body, "phone_screen", screen)}};
}

json props_for_scene(Database& db, const std::string& scene) {
    json arr = json::array();
    for (const auto& r : db.query("SELECT * FROM env_props WHERE scene=? ORDER BY fixed DESC, id", json::array({scene}))) {
        arr.push_back({{"id", jstr(r, "id", "")}, {"name", jstr(r, "name", "")}, {"kind", jstr(r, "kind", "prop")},
                       {"location", jstr(r, "location", "")}, {"fixed", jbool(r, "fixed", false)},
                       {"scene", jstr(r, "scene", scene)}});
    }
    return arr;
}

// Insert fixed anchors for a scene when missing; returns the newly registered props.
json ensure_props(Database& db, const std::string& scene) {
    const auto& anchors = scene == "street" ? street_anchors() : home_anchors();
    json added = json::array();
    std::string now = now_iso();
    for (const auto& a : anchors) {
        auto ex = db.one("SELECT id FROM env_props WHERE id=?", json::array({a.id}));
        if (ex) continue;
        db.exec("INSERT OR IGNORE INTO env_props(id,scene,location,name,kind,fixed,state_json,registered_by,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                json::array({a.id, scene, a.location, a.name, a.kind, 1, "{}", "fixed-anchor", now, now}));
        added.push_back({{"id", a.id}, {"name", a.name}, {"kind", a.kind}, {"location", a.location}, {"fixed", true}});
    }
    return added;
}

std::string join_obs(const std::vector<std::string>& obs) {
    std::vector<std::string> out;
    for (const auto& s : obs) {
        std::string t = trim(s);
        while (!t.empty() && (t.back() == '\xE3' || t.size() >= 3)) {
            // strip trailing "。" (E3 80 82) / "；" (EF BC 9B) for clean joining
            if (t.size() >= 3 && t.compare(t.size() - 3, 3, "\xE3\x80\x82") == 0) { t.erase(t.size() - 3); continue; }
            if (t.size() >= 3 && t.compare(t.size() - 3, 3, "\xEF\xBC\x9B") == 0) { t.erase(t.size() - 3); continue; }
            break;
        }
        if (!t.empty()) out.push_back(t);
    }
    if (out.empty()) return "";
    return join(out, "；") + "。";
}

std::string after_colon(const std::string& doing) {
    size_t p = doing.find("：");
    if (p == std::string::npos) p = doing.find(':');
    if (p != std::string::npos) {
        std::string s = trim(doing.substr(p + (doing[p] == ':' ? 1 : 3)));
        if (!s.empty()) return s;
    }
    for (const char* verb : {"回复他", "回复她", "回应他", "回应她", "回复", "回他", "回她", "回消息", "回一句",
                             "告诉", "通知", "发给", "发消息给", "发消息", "说"}) {
        size_t q = doing.find(verb);
        if (q != std::string::npos) {
            // A matched message verb with no trailing payload yields empty content
            // (callers default it to "好的"), never the verb text itself.
            return trim(doing.substr(q + std::string(verb).size()));
        }
    }
    return trim(doing);
}

struct MTool {
    std::string name;
    std::string target;
    json params = json::object();
};

json tool_list_json(const std::vector<MTool>& tools) {
    json arr = json::array();
    for (const auto& t : tools) {
        json o = {{"tool", t.name}};
        if (!t.target.empty()) o["target"] = t.target;
        if (t.params.is_object() && !t.params.empty()) o["params"] = t.params;
        arr.push_back(o);
    }
    return arr;
}

// ---------------------------------------------------------------------------
// Time / day-log / RNG / sleep helpers (env_kv; clock & weather in envtime.cpp)
// ---------------------------------------------------------------------------

int tool_count(const json& tools, const std::string& name) {
    if (!tools.is_object() || !tools.contains(name)) return 0;
    const auto& v = tools[name];
    if (v.is_number_integer()) return v.get<int>();
    if (v.is_number()) return static_cast<int>(v.get<double>());
    return 0;
}

std::string daylog_summary(const json& dl) {
    if (!dl.is_object()) return "";
    json tools = dl.value("tools", json::object());
    json counts = dl.value("counts", json::object());
    if (!tools.is_object()) tools = json::object();
    if (!counts.is_object()) counts = json::object();
    std::vector<std::string> bits;
    int phone_uses = jint(counts, "phone_uses", 0);
    if (phone_uses > 0) bits.push_back("看手机 " + std::to_string(phone_uses) + " 次");
    int outings = jint(counts, "outings", 0);
    if (outings > 0) bits.push_back("出门 " + std::to_string(outings) + " 次");
    int meals = jint(counts, "meals", 0);
    if (meals > 0) bits.push_back("吃饭 " + std::to_string(meals) + " 次");
    int naps = jint(counts, "naps", 0);
    if (naps > 0) bits.push_back("白天休息 " + std::to_string(naps) + " 次");
    int wash = tool_count(tools, "wash_face") + tool_count(tools, "brush_teeth");
    if (wash > 0) bits.push_back("洗漱 " + std::to_string(wash) + " 次");
    int shoes = tool_count(tools, "put_on_shoes") + tool_count(tools, "take_off_shoes");
    if (shoes > 0) bits.push_back("换鞋 " + std::to_string(shoes) + " 次");
    int moves = tool_count(tools, "move_to");
    if (moves > 0) bits.push_back("走动 " + std::to_string(moves) + " 次");
    int reads = tool_count(tools, "read");
    if (reads > 0) bits.push_back("看书 " + std::to_string(reads) + " 次");
    int late = jint(counts, "late_phone", 0);
    if (late > 0) bits.push_back("深夜看手机 " + std::to_string(late) + " 次");
    // No "今天：" prefix here: callers label it as 【今天】/今天： themselves.
    if (bits.empty()) return "还没做什么特别的事";
    return join(bits, "、");
}

json daylog_load(Database& db, const Config& cfg) {
    json ci = envtime::clock_info(db, cfg);
    std::string date = jstr(ci, "date", "");
    auto st = envtime::kv_get(db, "daylog");
    json dl = (st && st->is_object()) ? *st : json::object();
    if (jstr(dl, "date", "") == date && !date.empty()) return dl;
    // Date changed: archive the previous day's compact record (keep 3 days).
    if (dl.is_object() && !jstr(dl, "date", "").empty()) {
        auto arch = envtime::kv_get(db, "daylog_history");
        json arr = (arch && arch->is_array()) ? *arch : json::array();
        bool exists = false;
        for (const auto& x : arr) {
            if (x.is_object() && jstr(x, "date", "") == jstr(dl, "date", "")) exists = true;
        }
        if (!exists) {
            arr.push_back({{"date", jstr(dl, "date", "")}, {"summary", daylog_summary(dl)},
                           {"counts", dl.value("counts", json::object())},
                           {"last_night", dl.value("last_night", json(nullptr))}});
            while (arr.size() > 3) arr.erase(arr.begin());
            envtime::kv_set(db, "daylog_history", arr);
        }
    }
    return json{{"date", date},
                {"day", jint(ci, "day", 1)},
                {"counts", {{"phone_uses", 0}, {"late_phone", 0}, {"naps", 0}, {"meals", 0},
                            {"outings", 0}, {"sleeps", 0}}},
                {"tools", json::object()},
                {"entries", json::array()},
                {"last_night", nullptr}};
}

void daylog_save(Database& db, const json& dl) { envtime::kv_set(db, "daylog", dl); }

void daylog_record(Database& db, const Config& cfg, const std::string& tool, const std::string& summary) {
    if (tool.empty() || tool == "noop") return;
    json ci = envtime::clock_info(db, cfg);
    json dl = daylog_load(db, cfg);
    json tools = dl.value("tools", json::object());
    if (!tools.is_object()) tools = json::object();
    tools[tool] = tool_count(tools, tool) + 1;
    dl["tools"] = tools;
    json counts = dl.value("counts", json::object());
    if (!counts.is_object()) counts = json::object();
    int hour = jint(ci, "hour", 12);
    bool late = hour >= 21 || hour < 2;
    if (tool == "use_phone") {
        counts["phone_uses"] = jint(counts, "phone_uses", 0) + 1;
        if (late) counts["late_phone"] = jint(counts, "late_phone", 0) + 1;
    }
    if (tool == "take_phone" && late) {
        counts["late_phone"] = jint(counts, "late_phone", 0) + 1;
    }
    if (tool == "rest" && hour >= 7 && hour < 19) counts["naps"] = jint(counts, "naps", 0) + 1;
    if (tool == "eat") counts["meals"] = jint(counts, "meals", 0) + 1;
    if (tool == "walk_road") counts["outings"] = jint(counts, "outings", 0) + 1;
    dl["counts"] = counts;
    json entries = dl.value("entries", json::array());
    if (!entries.is_array()) entries = json::array();
    entries.push_back({{"at", jstr(ci, "time", "")}, {"tool", tool},
                       {"summary", utf8_truncate(summary, 90)}});
    while (entries.size() > 40) entries.erase(entries.begin());
    dl["entries"] = entries;
    daylog_save(db, dl);
}

// After a standby sleep cycle: attach the night record to the (possibly new)
// day's log so "today"/"last night" stay coherent across midnight.
void daylog_after_wake(Database& db, const Config& cfg, const json& last) {
    json dl = daylog_load(db, cfg);
    json counts = dl.value("counts", json::object());
    if (!counts.is_object()) counts = json::object();
    counts["sleeps"] = jint(counts, "sleeps", 0) + 1;
    dl["counts"] = counts;
    dl["last_night"] = last;
    daylog_save(db, dl);
}

double rng_double(Database& db, const Config& cfg) {
    json st = envtime::kv_get(db, "rng").value_or(json::object());
    if (!st.is_object()) st = json::object();
    uint64_t seed = 0;
    if (cfg.standby_seed != 0) {
        seed = static_cast<uint64_t>(cfg.standby_seed);
    } else {
        seed = static_cast<uint64_t>(jint64(st, "seed", 0));
        if (seed == 0) {
            seed = static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count()) ^
                   0x9E3779B97F4A7C15ULL;
        }
    }
    uint64_t counter = static_cast<uint64_t>(std::max<int64_t>(0, jint64(st, "counter", 0)));
    st["seed"] = static_cast<int64_t>(seed);
    st["counter"] = static_cast<int64_t>(counter + 1);
    envtime::kv_set(db, "rng", st);
    uint64_t z = seed + counter * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

int tool_minutes(const std::string& tool) {
    static const std::map<std::string, int> m = {
        {"look", 2}, {"move_to", 2}, {"put_on_shoes", 1}, {"take_off_shoes", 1},
        {"open_door", 1}, {"close_door", 1}, {"go_out", 3}, {"go_home", 3},
        {"walk_road", 15}, {"take_phone", 1}, {"use_phone", 5}, {"put_phone", 1},
        {"wash_face", 5}, {"brush_teeth", 3}, {"eat", 20}, {"cook", 15}, {"clean", 8},
        {"read", 12}, {"rest", 30}, {"send_message", 1}, {"take_item", 1}, {"put_item", 1},
        {"register_prop", 1},
    };
    auto it = m.find(tool);
    return it == m.end() ? 0 : it->second;
}

// Environment-facing sleep projection (also rendered in the prompt).
json sleep_view(Database& db) {
    json body = load_body(db);
    json sleep = envtime::kv_get(db, "sleep").value_or(json::object());
    if (!sleep.is_object()) sleep = json::object();
    json last = (sleep.contains("last") && sleep["last"].is_object()) ? sleep["last"] : json::object();
    bool in_bed = jbool(body, "in_bed", false);
    bool asleep = jbool(body, "asleep", false);
    std::string reason = jstr(body, "awake_reason", "");
    if (reason.empty() && in_bed) reason = jstr(last, "awake_reason", "");
    std::string brief;
    if (asleep) {
        brief = "正在睡觉（待机中）";
    } else if (in_bed && !reason.empty() && reason != "morning" && reason != "nap") {
        auto hm = [](const std::string& s) { return s.size() >= 16 ? s.substr(11, 5) : s; };
        std::string st = hm(jstr(last, "started_at", ""));
        std::string wk = hm(jstr(last, "woke_at", ""));
        if (reason == "thunder") brief = "夜里 " + st + " 睡下，" + wk + " 被雷声吵醒，还躺在床上没起来";
        else if (reason == "phone") brief = "夜里 " + st + " 睡下，" + wk + " 被手机响吵醒，还躺在床上没起来";
        else if (reason == "insomnia") brief = "夜里 " + st + " 躺下，" + wk + " 还醒着（失眠），还躺在床上";
        else brief = "还躺在床上醒着";
    } else if (in_bed) {
        // Lying in bed awake without a night-wake reason (e.g. after 休息, or
        // after waking normally and getting back into bed): do not misreport the
        // previous night's sleep as the current state.
        brief = "现在躺在床上醒着（还没睡着）";
    } else if (!last.empty()) {
        std::string start = jstr(last, "started_at", "");
        std::string woke = jstr(last, "woke_at", "");
        auto hm = [](const std::string& s) { return s.size() >= 16 ? s.substr(11, 5) : s; };
        std::string ar = jstr(last, "awake_reason", "");
        if (ar == "morning") brief = "昨夜 " + hm(start) + " 睡下，" + hm(woke) + " 自然醒";
        else if (ar == "nap") brief = "白天 " + hm(start) + " 小睡了一会儿，" + hm(woke) + " 醒";
        else if (ar == "thunder") brief = "夜里 " + hm(start) + " 睡下，" + hm(woke) + " 被雷声吵醒";
        else if (ar == "phone") brief = "夜里 " + hm(start) + " 睡下，" + hm(woke) + " 被手机响吵醒";
        else if (ar == "insomnia") brief = "夜里 " + hm(start) + " 躺下，" + hm(woke) + " 还醒着（失眠）";
        else brief = "上次睡眠 " + hm(start) + "–" + hm(woke);
    } else {
        brief = "还没睡过";
    }
    json last_out = json::object();
    if (!last.empty()) {
        last_out = {{"started_at", jstr(last, "started_at", "")},
                    {"woke_at", jstr(last, "woke_at", "")},
                    {"planned_wake_at", jstr(last, "planned_wake_at", "")},
                    {"awake_reason", jstr(last, "awake_reason", "")},
                    {"quality", jstr(last, "quality", "")},
                    {"woke_early", jbool(last, "woke_early", false)},
                    {"sleep_minutes", jint(last, "sleep_minutes", 0)},
                    {"description", jstr(last, "description", "")},
                    {"today_before", jstr(last, "today_before", "")},
                    {"events", last.value("events", json::array())}};
    }
    return json{{"asleep", asleep}, {"in_bed", in_bed}, {"awake_reason", reason},
                {"brief", brief}, {"last", last_out}};
}

}  // namespace

// ---------------------------------------------------------------------------
// Public environment / maintenance API
// ---------------------------------------------------------------------------

json PersonHub::surroundings_locked(bool allow_weather_sync) {
    ensure_agent(db_);
    auto row = db_.one("SELECT * FROM env_agent WHERE id=1");
    std::string scene = row ? jstr(*row, "scene", "home") : "home";
    std::string location = row ? jstr(*row, "location", "room") : "room";
    json body = load_body(db_);
    json time_info = envtime::clock_info(db_, cfg_);
    json weather = envtime::weather_info(db_, cfg_, allow_weather_sync);
    json sleep = sleep_view(db_);
    json daylog = daylog_load(db_, cfg_);
    ensure_props(db_, scene);  // fixed anchors are materialized for the current scene
    json phone = phone_object(db_);
    json phone_dyn = phone_dynamic(db_, phone, body);
    json env_props = props_for_scene(db_, scene);
    json world = world_.look("room", true);

    json anchors = json::array();
    json nearby = json::array();
    auto add_anchor = [&](const json& p, const char* kind_override = nullptr) {
        if (!p.is_object()) return;
        json a = {{"id", jstr(p, "id", "")}, {"name", jstr(p, "name", "")},
                  {"kind", kind_override ? kind_override : jstr(p, "kind", "prop")},
                  {"location", jstr(p, "location", "")}};
        anchors.push_back(a);
        std::string pl = jstr(p, "location", "");
        bool near = scene == "street" || pl == location ||
                    (scene == "home" && location == "room" && (pl == "room" || pl == "door" || pl == "kitchen" || pl == "bedroom" || pl == "bathroom")) ||
                    (scene == "home" && location == "door" && (pl == "door" || pl == "room"));
        if (near) {
            json n = a;
            n["fixed"] = jbool(p, "fixed", true);
            nearby.push_back(n);
        }
    };
    for (const auto& p : env_props) add_anchor(p);
    if (scene == "home") {
        for (const auto& o : world.value("objects", json::array())) {
            if (!o.is_object()) continue;
            std::string loc = jstr(o, "location", "");
            if (loc == "held" || loc == "fridge" || loc == "pot") continue;
            add_anchor({{"id", jstr(o, "id", "")}, {"name", jstr(o, "name", "")},
                        {"kind", jstr(o, "type", "object")}, {"location", loc}});
        }
    }

    json recent = json::array();
    auto evs = events_.list(EventFilter{});
    int n = 0;
    for (auto it = evs.rbegin(); it != evs.rend() && n < 4; ++it) {
        std::string topic = jstr(*it, "topic", "");
        if (topic != "maintenance_result" && topic != "prop_registered" && topic != "world_action" &&
            topic != "maintenance_action") {
            continue;
        }
        // Roleplay audit events are simulations: they must not appear as real
        // "recent changes" in the surroundings/environment.
        if (jbool(*it, "roleplay", false)) continue;
        json p = it->value("payload", json::object());
        std::string summary;
        if (topic == "maintenance_result") summary = jstr(p, "world_update", jstr(p, "scene_description", ""));
        else if (topic == "prop_registered") {
            std::string names;
            for (const auto& x : p.value("props", json::array())) {
                if (!x.is_object()) continue;
                if (!names.empty()) names += "、";
                names += jstr(x, "name", jstr(x, "id", ""));
            }
            summary = "注册场景道具：" + names;
        } else summary = jstr(p, "observation", topic);
        if (summary.empty()) continue;
        recent.push_back({{"topic", topic}, {"summary", utf8_truncate(summary, 160)},
                          {"at", jstr(*it, "occurred_at", jstr(*it, "at", ""))}});
        ++n;
    }
    // newest first in the display list
    std::reverse(recent.begin(), recent.end());

    json pos = {{"scene", scene}, {"scene_name", scene_name(scene)}, {"location", location},
                {"place", place_name(scene, location)}};
    json phone_view = {{"held", jbool(phone_dyn, "held", false)},
                       {"location", jstr(phone_dyn, "location", "")},
                       {"screen", jstr(phone_dyn, "screen", "home")},
                       {"app", jstr(phone_dyn, "app", "")},
                       {"screen_text", jstr(phone_dyn, "screen_text", "")},
                       {"screen_lines", phone_dyn.value("screen_lines", json::array())},
                       {"unread", phone_dyn.value("unread", 0)},
                       {"unanswered", phone_dyn.value("unanswered", 0)}};
    // For surroundings, phone screen content is only visible when the phone is held
    // (same perception gate as the prompt phone section).
    json prompt_dyn = {{"body", body}, {"phone", phone_view},
                       {"nearby", nearby}, {"recent_changes", recent}};
    json fixed = {{"layout", scene_layout(scene)}, {"anchors", anchors}};
    json today = {{"date", jstr(daylog, "date", "")}, {"day", jint(daylog, "day", 1)},
                  {"summary", daylog_summary(daylog)}, {"counts", daylog.value("counts", json::object())}};
    auto standby_kv = envtime::kv_get(db_, "standby");
    json standby = (standby_kv && standby_kv->is_object()) ? *standby_kv : json(nullptr);
    json out = {
        {"ok", true},
        {"scene", {{"id", scene}, {"name", scene_name(scene)}}},
        {"location", location},
        {"position", pos},
        {"fixed", fixed},
        {"dynamic", prompt_dyn},
        {"props", env_props},
        {"phone", phone_view},
        {"time", time_info},
        {"weather", weather},
        {"sleep", sleep},
        {"today", today},
        {"standby", standby},
        {"updated_at", now_iso()},
        {"note", "固定锚点位置不变；动态道具/位置/身体/手机屏幕/时间/天气/睡眠由维护层随行动与网络同步更新。手机未拿在手上时看不到屏幕内容。"},
    };
    // Compact human-readable summary (UI/DSH/timeline).
    std::ostringstream sum;
    sum << scene_name(scene) << "·" << place_name(scene, location) << "；"
        << jstr(time_info, "now", "") << "（" << jstr(time_info, "period", "") << "）";
    if (jbool(weather, "synced", false)) sum << "；" << jstr(weather, "city", "") << " " << jstr(weather, "condition", "");
    else if (jbool(weather, "enabled", true) == false) sum << "；天气未启用";
    else sum << "；天气未同步";
    sum << "；手机：" << jstr(phone_view, "screen_text", "");
    sum << "；鞋=" << (jbool(body, "shoes_on", false) ? "穿着" : "没穿")
        << "，脸=" << (jbool(body, "face_washed", false) ? "洗过" : "没洗")
        << "，牙=" << (jbool(body, "teeth_brushed", false) ? "刷过" : "没刷")
        << "，门=" << (jbool(body, "door_open", false) ? "开着" : "关着");
    if (jbool(body, "asleep", false)) sum << "，正在睡觉";
    else if (jbool(body, "in_bed", false)) sum << "，在床上醒着";
    out["summary"] = sum.str();
    return out;
}

json PersonHub::environment() {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    return surroundings_locked(true);
}

json PersonHub::weather_refresh() {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    json w = envtime::weather_refresh(db_, cfg_);
    return json{{"ok", jbool(w, "synced", false)}, {"weather", w},
                {"environment", surroundings_locked(false)}};
}

json PersonHub::maintenance_time(const json& body) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    bool changed = false;
    if (body.is_object() && body.contains("set")) {
        if (!body["set"].is_string()) throw ApiError(400, "bad_request", "set must be a string like 'YYYY-MM-DD HH:MM'");
        if (!envtime::clock_set(db_, cfg_, body["set"].get<std::string>())) {
            throw ApiError(400, "bad_request", "invalid time; expected 'YYYY-MM-DD HH:MM'");
        }
        changed = true;
    }
    if (body.is_object() && body.contains("advance_minutes")) {
        if (!body["advance_minutes"].is_number()) {
            throw ApiError(400, "bad_request", "advance_minutes must be a number");
        }
        double raw = body["advance_minutes"].get<double>();
        int minutes = static_cast<int>(std::lround(raw));
        if (minutes < 0) throw ApiError(400, "bad_request", "advance_minutes must be >= 0");
        if (minutes > 7 * 24 * 60) minutes = 7 * 24 * 60;
        envtime::clock_advance_minutes(db_, cfg_, minutes);
        changed = true;
    }
    if (body.is_object() && jbool(body, "sync_real", false)) {
        envtime::clock_set_ms(db_, cfg_, envtime::real_now_ms());
        changed = true;
    }
    if (!changed) throw ApiError(400, "bad_request", "provide set, advance_minutes or sync_real");
    // Setting/advancing the clock is a local control action: never trigger a
    // blocking network weather sync from it.
    json env = surroundings_locked(false);
    return json{{"ok", true}, {"time", env["time"]}, {"environment", env}};
}

json PersonHub::maintenance_tools() {
    json tools = json::array({
        {{"name", "walk_road"}, {"description", "走到街上/沿路行走：注册路面的固定道具（路面、人行道、电线杆、路灯、斑马线、路缘）；在家时会先穿鞋、开门、出门。"}, {"params", json::array({"doing"})}},
        {{"name", "go_out"}, {"description", "出门到街边（先穿鞋、开门）。"}, {"params", json::array()}},
        {{"name", "go_home"}, {"description", "从街上回家到玄关（关门、换鞋）。"}, {"params", json::array()}},
        {{"name", "put_on_shoes"}, {"description", "在玄关穿鞋。"}, {"params", json::array()}},
        {{"name", "take_off_shoes"}, {"description", "在玄关换鞋/脱鞋。"}, {"params", json::array()}},
        {{"name", "open_door"}, {"description", "打开家门。"}, {"params", json::array()}},
        {{"name", "close_door"}, {"description", "关好家门。"}, {"params", json::array()}},
        {{"name", "wash_face"}, {"description", "走到洗手间洗脸（自动补全洗手台/镜子/毛巾锚点）。"}, {"params", json::array()}},
        {{"name", "brush_teeth"}, {"description", "走到洗手间刷牙（自动补全牙刷锚点）。"}, {"params", json::array()}},
        {{"name", "take_phone"}, {"description", "拿起手机（送达排队外部消息）；更新手机/手里状态。"}, {"params", json::array()}},
        {{"name", "use_phone"}, {"description", "看手机：必要时先拿起；把手机屏幕切到主屏/聊天并更新屏幕内容。"}, {"params", json::array()}},
        {{"name", "put_phone"}, {"description", "把手机放回书桌（屏幕熄灭/主屏）。"}, {"params", json::array()}},
        {{"name", "eat"}, {"description", "走到厨房吃饭：有鱼时先做饭，注册餐桌/碗/筷子，更新吃饭状态。"}, {"params", json::array()}},
        {{"name", "sleep"}, {"description", "睡觉：要求已在家、已换鞋、洗过脸刷过牙、关好门、在卧室床边；否则返回场景描述并拦截。"}, {"params", json::array()}},
        {{"name", "get_up"}, {"description", "下床/起床。"}, {"params", json::array()}},
        {{"name", "read"}, {"description", "在书桌旁看书。"}, {"params", json::array()}},
        {{"name", "clean"}, {"description", "在厨房打扫/收拾锅具。"}, {"params", json::array()}},
        {{"name", "cook"}, {"description", "在厨房做饭（鱼从冰箱到锅）。"}, {"params", json::array()}},
        {{"name", "rest"}, {"description", "到卧室躺下休息（不要求完整睡前流程）。"}, {"params", json::array()}},
        {{"name", "look"}, {"description", "环顾四周，让未注意观察进入视野。"}, {"params", json::array()}},
        {{"name", "move_to"}, {"description", "在家内移动到 room/desk/kitchen/bedroom/door/bathroom。"}, {"params", json::array({"location"})}},
        {{"name", "send_message"}, {"description", "发消息：手机在手且回复手机会走 phone_reply→Outbox；否则入 Outbox 等适配器投递（不直接发真实平台）。"}, {"params", json::array({"content", "channel"})}},
        {{"name", "register_prop"}, {"description", "动态注册场景道具（非固定锚点，如特定物件）。"}, {"params", json::array({"id", "name", "location", "kind"})}},
        {{"name", "take_item"}, {"description", "拿起房间物件（书/鱼/锅等）。"}, {"params", json::array({"target"})}},
        {{"name", "put_item"}, {"description", "放下房间物件（默认放回书桌/锅）。"}, {"params", json::array({"target", "container"})}},
        {{"name", "advance_time"}, {"description", "让世界时间流逝若干分钟（维护层/测试/UI 用；不产生睡眠事件）。"}, {"params", json::array({"minutes"})}},
        {{"name", "sync_weather"}, {"description", "立即从网络同步今日天气并缓存（Open-Meteo 兼容）。"}, {"params", json::array()}},
        {{"name", "set_clock"}, {"description", "设置模拟世界时钟（测试/回放/调试；格式 YYYY-MM-DD HH:MM）。"}, {"params", json::array({"datetime"})}},
    });
    return json{{"ok", true}, {"tools", tools}, {"count", tools.size()},
                {"note", "维护层工具：意识层看不到也不能调用；只由维护层根据 doing 使用。维护层校验连续性，失败时返回场景描述且不改环境。sleep 成功后维护层会进入待机循环（到次日早上；可能因打雷/手机响/失眠概率性唤醒并更新世界）。"}};
}

// ---------------------------------------------------------------------------
// Maintenance execution: plan → continuity precheck → tools → environment
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Maintenance standby loop (sleep → standby until morning, probabilistic wake)
// ---------------------------------------------------------------------------
//
// The consciousness layer decided "睡觉" and the maintenance layer verified the
// continuity preconditions. The maintenance layer now decides the loop:
//   * night sleep (19:00–07:00): standby until next 07:00; daytime sleep: 2h nap;
//   * step the night in 15-minute ticks and evaluate grounded wake events:
//       - thunder: only when network-synced weather says thunder today;
//       - phone: only when unanswered/pending phone notifications are waiting
//         (more waiting notifications → higher probability; never leaks content
//         or count into the prompt);
//       - insomnia: base probability + today's behavior (daytime naps, late
//         phone use, re-sleeping right after a night wake);
//   * wake early → still in bed, `awake_reason` = thunder|phone|insomnia;
//     otherwise natural morning wake → out of bed at 07:00;
//   * all decisions/evidence go into the `standby_loop` event and `sleep` kv.
//
// The loop runs when the sleep tool executes (deterministic, testable) and
// changes world state exactly as an asynchronous wake would: clock, body,
// `sleep.last`, `today.last_night`, events, and the returned world_update.

namespace {

struct StandbyEvent {
    std::string type;
    int tick = 0;
    double prob = 0.0;
    bool on = false;
    json evidence = json::array();
    std::string desc;
};

std::string clamp_hm(const std::string& dt) { return dt.size() >= 16 ? dt.substr(11, 5) : dt; }

double round3(double v) { return std::round(v * 1000.0) / 1000.0; }

}  // namespace

json PersonHub::standby_sleep_locked(const std::string& thread_id, bool roleplay,
                                     std::vector<std::string>& event_ids) {
    const Config& cfg = cfg_;
    int64_t start_ms = envtime::clock_now_ms(db_, cfg);
    envtime::LocalTime lt = envtime::local_time(start_ms, cfg.timezone_offset_min);
    json sleep_kv = envtime::kv_get(db_, "sleep").value_or(json::object());
    if (!sleep_kv.is_object()) sleep_kv = json::object();
    json prev_last = (sleep_kv.contains("last") && sleep_kv["last"].is_object()) ? sleep_kv["last"] : json::object();
    std::string prev_reason = jstr(prev_last, "awake_reason", "");
    json daylog = daylog_load(db_, cfg);
    // Roleplay standby is a simulation: never trigger a network weather sync.
    json weather = envtime::weather_info(db_, cfg, !roleplay);
    bool weather_synced = jbool(weather, "synced", false);
    bool thunder_weather = weather_synced && jbool(weather, "thunder", false);
    bool rain_weather = weather_synced && jbool(weather, "rain", false);
    bool snow_weather = weather_synced && jbool(weather, "snow", false);
    int phone_waiting = static_cast<int>(
        db_.scalar_int("SELECT COUNT(*) AS n FROM phone_messages WHERE status IN ('pending','delivered')"));

    // ---- standby window: night → next 07:00; daytime → 2h nap -----------------
    bool day_sleep = !(lt.hour >= 19 || lt.hour < 7);
    int64_t wake_ms = 0;
    if (!day_sleep) {
        if (lt.hour < 7) {
            wake_ms = envtime::local_to_ms(lt.year, lt.month, lt.day, 7, 0, cfg.timezone_offset_min);
            if (wake_ms <= start_ms) wake_ms += 86400000LL;
        } else {
            envtime::LocalTime tm = envtime::local_time(start_ms + 86400000LL, cfg.timezone_offset_min);
            wake_ms = envtime::local_to_ms(tm.year, tm.month, tm.day, 7, 0, cfg.timezone_offset_min);
        }
    } else {
        wake_ms = start_ms + 120 * 60000LL;
    }
    int total_min = static_cast<int>(std::max<int64_t>(1, (wake_ms - start_ms) / 60000LL));
    int ticks = std::max(1, (total_min + 14) / 15);
    auto tick_ms = [&](int ti) {
        int64_t off = std::min<int64_t>(total_min, static_cast<int64_t>(ti + 1) * 15);
        return start_ms + off * 60000LL;
    };

    // ---- grounded probabilities ----------------------------------------------
    json counts = daylog.value("counts", json::object());
    if (!counts.is_object()) counts = json::object();
    int naps = jint(counts, "naps", 0);
    int late_phone = jint(counts, "late_phone", 0);
    bool resleep = (prev_reason == "thunder" || prev_reason == "phone" || prev_reason == "insomnia");
    // Daytime naps do not evaluate night wake events (the night loop is for
    // overnight standby); probabilities are 0 so `considered` stays honest.
    double thunder_prob = (thunder_weather && !day_sleep) ? cfg.standby_thunder_prob : 0.0;
    double msg_prob = 0.0;
    if (!day_sleep) {
        if (phone_waiting >= 2) {
            msg_prob = std::min(0.95, cfg.standby_message_prob + 0.08 * std::min(phone_waiting - 2, 4));
        } else if (phone_waiting == 1) {
            msg_prob = cfg.standby_message_prob * 0.3;
        }
    }
    double ins_prob = 0.0;
    if (!day_sleep) {
        ins_prob = cfg.standby_insomnia_prob + 0.14 * std::min(naps, 2) + 0.08 * std::min(late_phone, 2) +
                   (resleep ? 0.20 : 0.0);
        if (ins_prob > 0.9) ins_prob = 0.9;
    }

    std::vector<StandbyEvent> evs;
    if (!day_sleep && ticks >= 3) {
        int last_ok = std::min(ticks - 2, 999);  // leave the final tick(s) for waking
        auto pick_tick = [&](int hi) {
            hi = std::min(hi, last_ok);
            if (hi < 0) hi = 0;
            int n = hi + 1;
            double r = rng_double(db_, cfg);
            int pick = static_cast<int>(std::floor(r * n));
            if (pick >= n) pick = n - 1;
            return pick;
        };
        {
            StandbyEvent e;
            e.type = "thunder";
            e.prob = thunder_prob;
            e.evidence = json::array({std::string("weather=") + jstr(weather, "condition", "?"),
                                      std::string("thunder=") + (thunder_weather ? "true" : "false")});
            e.desc = "外面的雷一直打，把你吵醒了。你睁开眼，窗外一道闪电，雨点噼里啪啦砸在玻璃上，雷声一阵接一阵。";
            if (e.prob > 0.0 && rng_double(db_, cfg) < e.prob) {
                e.on = true;
                e.tick = pick_tick(std::min(12, ticks - 2));  // within first ~3h
            }
            evs.push_back(e);
        }
        {
            StandbyEvent e;
            e.type = "phone";
            e.prob = msg_prob;
            e.evidence = json::array({phone_waiting >= 2 ? "睡前手机有未处理通知（持续震响）" : "睡前手机有一条未处理通知"});
            e.desc = "手机在书桌上一直震、屏幕亮了又亮，把你吵醒了。你还没拿手机，看不到是谁发的、有什么消息。";
            if (e.prob > 0.0 && rng_double(db_, cfg) < e.prob) {
                e.on = true;
                e.tick = pick_tick(std::min(10, ticks - 2));  // within first ~2.5h
            }
            evs.push_back(e);
        }
        {
            StandbyEvent e;
            e.type = "insomnia";
            e.prob = ins_prob;
            e.evidence = json::array({"基础概率", "今日作息/行为推断"});
            if (naps > 0) e.evidence.push_back("今天白天休息过（不困）");
            if (late_phone > 0) e.evidence.push_back("今天深夜用过手机（脑子还兴奋）");
            if (resleep) e.evidence.push_back("刚被吵醒又尝试入睡");
            e.desc = "你在床上翻来覆去，越想睡越睡不着——失眠了。屋里很静，脑子却清醒得很。";
            if (e.prob > 0.0 && rng_double(db_, cfg) < e.prob) {
                e.on = true;
                e.tick = pick_tick(std::min(6, ticks - 2));  // within first ~1.5h
            }
            evs.push_back(e);
        }
    }

    int chosen = -1;
    for (size_t i = 0; i < evs.size(); ++i) {
        if (!evs[i].on) continue;
        if (chosen < 0 || evs[i].tick < evs[chosen].tick) chosen = static_cast<int>(i);
    }
    bool woke_early = chosen >= 0;
    int64_t end_ms = woke_early ? tick_ms(evs[chosen].tick) : wake_ms;
    if (woke_early && end_ms >= wake_ms) {
        end_ms = std::max(start_ms + 60000LL, wake_ms - 60000LL);
    }
    int slept_min = static_cast<int>(std::max<int64_t>(1, (end_ms - start_ms) / 60000LL));

    std::string start_dt = envtime::local_datetime(start_ms, cfg.timezone_offset_min);
    std::string end_dt = envtime::local_datetime(end_ms, cfg.timezone_offset_min);
    std::string wake_dt = envtime::local_datetime(wake_ms, cfg.timezone_offset_min);
    std::string start_hm = clamp_hm(start_dt);
    std::string end_hm = clamp_hm(end_dt);

    std::string wake_reason;
    std::string quality;
    std::string world_update;
    if (woke_early) {
        const StandbyEvent& e = evs[chosen];
        wake_reason = e.type;
        quality = e.type;
        if (e.type == "insomnia") {
            world_update = "你 " + start_hm + " 躺下，躺了 " + std::to_string(slept_min) +
                           " 分钟，翻来覆去、越想睡越睡不着——失眠了，还醒着躺在床上。";
        } else {
            world_update = "你 " + start_hm + " 躺下睡了。夜里 " + end_hm + "，" + e.desc +
                           "你还在床上，没下床。";
        }
    } else if (day_sleep) {
        wake_reason = "nap";
        quality = "nap";
        world_update = "你 " + start_hm + " 躺下睡了个午觉，" + end_hm + " 自然醒了。";
    } else {
        wake_reason = "morning";
        quality = "morning";
        world_update = "你 " + start_hm + " 躺下睡了，一觉睡到早上 " + end_hm + " 自然醒。天亮了，新的一天开始了。";
        if (snow_weather) world_update += "窗外飘着雪。";
        else if (rain_weather) world_update += "窗外还下着雨。";
        else if (thunder_weather) world_update += "窗外天阴着，像是下过雷雨。";
    }

    // ---- apply state: clock, body, sleep kv, daylog, events ------------------
    json events_json = json::array();
    for (const auto& e : evs) {
        if (!e.on) continue;
        events_json.push_back({{"type", e.type},
                               {"at", envtime::local_datetime(tick_ms(e.tick), cfg.timezone_offset_min)},
                               {"probability", round3(e.prob)},
                               {"evidence", e.evidence},
                               {"description", e.desc}});
    }
    bool in_bed_after = woke_early;
    json body = load_body(db_);
    body["in_bed"] = in_bed_after;
    body["asleep"] = false;
    body["awake_reason"] = wake_reason;
    body["last_tool"] = "sleep";
    auto row = db_.one("SELECT scene FROM env_agent WHERE id=1");
    std::string scene = row ? jstr(*row, "scene", "home") : "home";
    save_agent(db_, scene, "bedroom", body);

    json last = {{"started_at", start_dt},
                 {"woke_at", end_dt},
                 {"planned_wake_at", wake_dt},
                 {"awake_reason", wake_reason},
                 {"quality", quality},
                 {"woke_early", woke_early},
                 {"sleep_minutes", slept_min},
                 {"day_sleep", day_sleep},
                 {"events", events_json},
                 {"description", world_update},
                 {"weather", {{"synced", weather_synced}, {"condition", jstr(weather, "condition", "")},
                              {"thunder", thunder_weather}, {"rain", rain_weather}, {"snow", snow_weather}}},
                 {"today_before", daylog_summary(daylog)}};
    sleep_kv["asleep"] = false;
    sleep_kv["in_bed"] = in_bed_after;
    sleep_kv["awake_reason"] = wake_reason;
    sleep_kv["last"] = last;
    sleep_kv["updated_at"] = now_iso();
    envtime::kv_set(db_, "sleep", sleep_kv);

    envtime::clock_set_ms(db_, cfg, end_ms);
    daylog_after_wake(db_, cfg, last);

    json evidence_summary = json::array();
    for (const auto& e : evs) {
        if (!e.on) continue;
        evidence_summary.push_back({{"type", e.type}, {"probability", round3(e.prob)}, {"evidence", e.evidence}});
    }
    EventInput se;
    se.topic = "standby_loop";
    se.producer = "maintenance";
    se.thread_id = thread_id;
    se.roleplay = roleplay;
    se.payload = {{"started_at", start_dt},
                  {"planned_wake_at", wake_dt},
                  {"woke_at", end_dt},
                  {"woke_early", woke_early},
                  {"awake_reason", wake_reason},
                  {"quality", quality},
                  {"sleep_minutes", slept_min},
                  {"ticks", ticks},
                  {"events", events_json},
                  {"considered", {{"thunder_prob", round3(thunder_prob)}, {"message_prob", round3(msg_prob)},
                                  {"insomnia_prob", round3(ins_prob)}}},
                  {"weather", last["weather"]},
                  {"behavior", {{"naps_today", naps > 0}, {"late_phone_today", late_phone > 0},
                                {"resleep_after_wake", resleep}, {"day_sleep", day_sleep},
                                {"summary", daylog_summary(daylog)}}},
                  {"world_update", world_update}};
    json sev = events_.append(se);
    event_ids.push_back(sev["id"]);

    json effects = {{"in_bed", in_bed_after},
                    {"asleep", false},
                    {"sleep_quality", quality},
                    {"wake_reason", wake_reason},
                    {"woke_at", end_dt},
                    {"woke_early", woke_early},
                    {"sleep_minutes", slept_min}};
    json standby_info = {{"ran", true}, {"from", start_dt}, {"to", end_dt}, {"planned_wake_at", wake_dt},
                         {"woke_early", woke_early}, {"quality", quality}, {"awake_reason", wake_reason},
                         {"ticks", ticks}, {"events", events_json},
                         {"considered", {{"thunder_prob", round3(thunder_prob)}, {"message_prob", round3(msg_prob)},
                                         {"insomnia_prob", round3(ins_prob)}}},
                         {"event_id", sev["id"]}};
    envtime::kv_set(db_, "standby", standby_info);
    json considered_out = {{"thunder_prob", round3(thunder_prob)}, {"message_prob", round3(msg_prob)},
                           {"insomnia_prob", round3(ins_prob)}};
    json behavior_out = {{"naps_today", naps > 0}, {"late_phone_today", late_phone > 0},
                         {"resleep_after_wake", resleep}, {"day_sleep", day_sleep},
                         {"summary", daylog_summary(daylog)}};
    return json{{"ok", true},
                {"ran", true},
                {"world_update", world_update},
                {"quality", quality},
                {"sleep_quality", quality},
                {"awake_reason", wake_reason},
                {"woke_early", woke_early},
                {"woke_at", end_dt},
                {"started_at", start_dt},
                {"from", start_dt},
                {"to", end_dt},
                {"planned_wake_at", wake_dt},
                {"sleep_minutes", slept_min},
                {"events", events_json},
                {"considered", considered_out},
                {"behavior", behavior_out},
                {"weather", last["weather"]},
                {"effects", effects},
                {"standby", standby_info},
                {"last", last}};
}

json PersonHub::maintenance_execute_locked(const std::string& doing_raw, const std::string& thought,
                                           const std::string& thread_id, bool roleplay,
                                           std::vector<std::string>& event_ids,
                                           std::vector<std::string>& warnings,
                                           json& action_results, json& executed_actions,
                                           std::vector<std::string>& action_ids,
                                           json& outbox_items, json& outbox_ids,
                                           int& actions_failed, json& maintenance_out) {
    ensure_agent(db_);
    auto row = db_.one("SELECT * FROM env_agent WHERE id=1");
    std::string scene = row ? jstr(*row, "scene", "home") : "home";
    std::string location = row ? jstr(*row, "location", "room") : "room";
    json body = load_body(db_);
    json phone = phone_object(db_);
    bool phone_held = jstr(phone, "location", "") == "held";
    std::string doing = trim(doing_raw);
    if (doing.empty()) doing = "看看周围";
    std::string dlow = low(doing);

    json trace = json::array();
    json prop_ids = json::array();
    std::string world_update;
    std::string scene_description;
    json sleep_info = json(nullptr);
    auto reload_agent = [&]() {
        auto r = db_.one("SELECT * FROM env_agent WHERE id=1");
        if (r) {
            scene = jstr(*r, "scene", scene);
            location = jstr(*r, "location", location);
        }
        body = load_body(db_);
        phone_held = jstr(phone_object(db_), "location", "") == "held";
    };
    // Roleplay is simulation only: snapshot the layered environment (agent,
    // props, env_kv clock/weather/sleep/daylog/rng, plus phone object state) so
    // a roleplay maintenance turn never mutates the real environment, time,
    // weather, sleep record or phone screen. World actions already run through
    // the roleplay path in WorldStore; this covers the maintenance-owned tables
    // and phone state written by maintenance tools.
    auto take_env_snapshot = [&]() -> json {
        json snap = json::object();
        if (auto r = db_.one("SELECT * FROM env_agent WHERE id=1")) snap["agent"] = *r;
        json props = json::array();
        for (const auto& r : db_.query("SELECT * FROM env_props ORDER BY id", json::array())) props.push_back(r);
        snap["props"] = props;
        json kv = json::array();
        for (const auto& r : db_.query("SELECT * FROM env_kv ORDER BY key", json::array())) kv.push_back(r);
        snap["kv"] = kv;
        // Full phone row (location/state/version/updated_at) so roleplay phone
        // actions cannot even bump the real object's version/updated_at.
        if (auto r = db_.one("SELECT * FROM world_objects WHERE id='phone'")) {
            snap["phone"] = *r;
        }
        return snap;
    };
    auto restore_env_snapshot = [&](const json& snap) {
        if (!snap.is_object()) return;
        db_.exec("DELETE FROM env_agent");
        if (snap.contains("agent") && snap["agent"].is_object()) {
            const json& a = snap["agent"];
            db_.exec("INSERT INTO env_agent(id,scene,location,body_json,updated_at) VALUES(1,?,?,?,?)",
                     json::array({jstr(a, "scene", "home"), jstr(a, "location", "room"),
                                  jstr(a, "body_json", "{}"), jstr(a, "updated_at", now_iso())}));
        } else {
            ensure_agent(db_);
        }
        db_.exec("DELETE FROM env_props");
        for (const auto& p : snap.value("props", json::array())) {
            if (!p.is_object()) continue;
            db_.exec("INSERT OR REPLACE INTO env_props(id,scene,location,name,kind,fixed,state_json,registered_by,created_at,updated_at) "
                     "VALUES(?,?,?,?,?,?,?,?,?,?)",
                     json::array({jstr(p, "id", ""), jstr(p, "scene", "home"), jstr(p, "location", ""),
                                  jstr(p, "name", ""), jstr(p, "kind", "prop"), jint(p, "fixed", 0),
                                  jstr(p, "state_json", "{}"), jstr(p, "registered_by", "maintenance"),
                                  jstr(p, "created_at", now_iso()), jstr(p, "updated_at", now_iso())}));
        }
        db_.exec("DELETE FROM env_kv");
        for (const auto& kv : snap.value("kv", json::array())) {
            if (!kv.is_object()) continue;
            db_.exec("INSERT OR REPLACE INTO env_kv(key,value_json,updated_at) VALUES(?,?,?)",
                     json::array({jstr(kv, "key", ""), jstr(kv, "value_json", "{}"),
                                  jstr(kv, "updated_at", now_iso())}));
        }
        if (snap.contains("phone") && snap["phone"].is_object()) {
            const json& ph = snap["phone"];
            db_.exec("UPDATE world_objects SET location=?, state_json=?, version=?, updated_at=? WHERE id='phone'",
                     json::array({jstr(ph, "location", "desk"), jstr(ph, "state_json", "{}"),
                                  jint(ph, "version", 1), jstr(ph, "updated_at", now_iso())}));
        }
        reload_agent();
    };
    const json rp_snapshot = roleplay ? take_env_snapshot() : json(nullptr);
    bool blocked = false;
    bool unhandled = false;
    json missing = json::array();
    std::vector<std::string> tool_names;
    std::vector<std::string> observations;

    auto env_summary = [&]() {
        return std::string(scene_name(scene)) + "·" + place_name(scene, location) +
               "；鞋" + (jbool(body, "shoes_on", false) ? "穿着" : "没穿") +
               "，脸" + (jbool(body, "face_washed", false) ? "洗过" : "没洗") +
               "，牙" + (jbool(body, "teeth_brushed", false) ? "刷过" : "没刷") +
               "，门" + (jbool(body, "door_open", false) ? "开着" : "关着") +
               "，手机" + (phone_held ? "在手上" : "不在手上");
    };
    auto set_blocked = [&](const std::string& desc, std::initializer_list<const char*> miss) {
        blocked = true;
        scene_description = desc;
        missing = json::array();
        for (const char* m : miss) missing.push_back(m);
    };

    // ---- plan -----------------------------------------------------------
    std::vector<MTool> tools;
    auto add = [&](const std::string& name, const std::string& target = "", const json& params = json::object()) {
        tools.push_back(MTool{name, target, params});
    };
    const bool in_bed = jbool(body, "in_bed", false);
    const bool shoes_on = jbool(body, "shoes_on", false);
    const bool face_washed = jbool(body, "face_washed", false);
    const bool teeth_brushed = jbool(body, "teeth_brushed", false);
    const bool door_open = jbool(body, "door_open", false);

    // A verb occurrence preceded (in the same clause) by a negation such as
    // "没有/不/别/未/无" is not a positive action: real models emit neutral
    // doings like "待在原地，没有躺下" or "没有出门". A punctuation mark between
    // the negation and the verb ends the negation scope ("不困，想睡觉" is positive).
    auto positive_any = [&](std::initializer_list<const char*> verbs) -> bool {
        auto is_negated = [&](const std::string& pre) -> bool {
            for (const char* nt : {"没有", "没", "不", "别", "未", "无"}) {
                std::string t = nt;
                size_t np = pre.rfind(t);
                if (np == std::string::npos) continue;
                std::string after = pre.substr(np + t.size());
                bool boundary = after.find("，") != std::string::npos || after.find(",") != std::string::npos ||
                                after.find("；") != std::string::npos || after.find(";") != std::string::npos ||
                                after.find("。") != std::string::npos || after.find("、") != std::string::npos ||
                                after.find(" ") != std::string::npos || after.find("的") != std::string::npos ||
                                after.find("是") != std::string::npos;
                if (!boundary && after.size() <= 9) return true;
            }
            return false;
        };
        for (const char* vp : verbs) {
            std::string v = vp;
            size_t pos = 0;
            while ((pos = dlow.find(v, pos)) != std::string::npos) {
                size_t from = pos > 12 ? pos - 12 : 0;
                std::string pre = dlow.substr(from, pos - from);
                if (!is_negated(pre)) return true;
                pos += v.size();
            }
        }
        return false;
    };
    // "准备睡觉 / 躺到床上准备睡觉 / 打算睡" is lying down to get ready, not a
    // commitment to fall asleep now: map to rest (in bed awake), never to a full
    // standby sleep. Real models phrase "还没睡，先躺到床上准备睡觉" this way.
    const bool rest_prep = has_any(dlow, {"准备睡", "准备睡觉", "准备入睡", "打算睡", "打算睡觉",
                                          "躺到床上", "躺到床", "去床上躺"});
    auto is_sleep = !rest_prep && positive_any({"睡觉", "晚安", "睡了", "去睡", "上床睡", "睡吧", "想睡", "直接睡", "先睡", "睡一觉",
                                                "继续睡", "再睡", "接着睡", "回去睡", "睡回笼觉", "补觉",
                                                "sleep", "go to bed", "goodnight", "bedtime"});
    auto is_get_up = positive_any({"起床", "下床", "起来", "get up", "wake up", "get out of bed"});
    auto is_walk = positive_any({"散步", "走路", "走在路上", "在路上走", "去路上", "压马路", "走走", "逛逛", "walk", "stroll"});
    auto is_go_out = positive_any({"出门", "出去", "上街", "去外面", "到外面", "go out", "leave home", "outside"});
    auto is_go_home = positive_any({"回家", "回屋", "回去", "往家走", "往家", "到家", "回趟家", "go home", "back home"});
    auto is_wash = positive_any({"洗漱", "洗脸", "洗把脸", "wash face", "wash up"});
    auto is_brush = positive_any({"刷牙", "brush teeth"});
    auto is_shoes_off = positive_any({"换鞋", "脱鞋", "换拖鞋", "take off shoes"});
    auto is_shoes_on = positive_any({"穿鞋", "穿上鞋", "put on shoes"});
    auto is_open_door = positive_any({"开门", "打开门", "open door"});
    auto is_close_door = positive_any({"关门", "关上门", "close door"});
    auto is_phone_put = positive_any({"放下手机", "收起手机", "把手机放", "put phone", "put down phone"});
    auto is_phone_look = positive_any({"看手机", "看消息", "刷手机", "打开手机", "看看手机", "查看手机", "看下手机", "look at phone", "check phone"});
    auto is_phone_take = positive_any({"拿起手机", "拿手机", "取手机", "拿一下手机", "take phone"});
    auto is_eat = positive_any({"吃饭", "吃个饭", "吃点东西", "吃午饭", "吃晚饭", "吃早饭", "吃一口", "eat"});
    auto is_read = positive_any({"看书", "读书", "阅读", "read"});
    auto is_clean = positive_any({"打扫", "收拾", "清理", "洗锅", "洗碗", "clean"});
    auto is_cook = positive_any({"做饭", "煮饭", "下厨", "做点吃", "cook"});
    auto is_rest = positive_any({"休息", "歇会", "歇一下", "躺下", "小憩", "rest"});
    auto is_look = positive_any({"环顾", "看看四周", "看看周围", "观察", "四处看看", "look around"});
    auto is_send = positive_any({"发消息", "发给", "告诉", "通知", "回他", "回她", "回应他", "回应她", "回复", "回消息", "回一句", "send message", "reply"});
    // Neutral / answer-only `doing` phrases real models emit for pure questions
    // ("回答用户", "待在房间里回答", "看一眼时间", "望向窗外"): they must not move
    // the body or send a message; treat as noop with an explanatory observation.
    // Explicit message verbs or a "：" payload keep the send path.
    const bool has_msg_verb = has_any(dlow, {"发消息", "发给", "告诉", "通知", "回他", "回她", "回应他", "回应她",
                                             "回消息", "回一句", "send message", "reply"});
    const bool has_payload = dlow.find("：") != std::string::npos || dlow.find(":") != std::string::npos;
    const bool is_answer_only = has_any(dlow, {"回答", "解答", "回应"}) && !has_payload && !has_msg_verb;
    const bool is_neutral = has_any(dlow, {"待在", "待着", "待一会", "待会儿", "留在", "站在原地", "看时间", "看看时间",
                                           "不想起床", "不起床", "不想动", "不想出门", "不出门", "不出去", "不想睡", "不睡",
                                           "不睡觉", "睡不着", "不想吃", "不吃", "不想看书", "不看书", "没有出门", "没有躺下", "不想躺",
                                           "看一眼时间", "看了一眼时间", "看了一眼表", "看了下时间", "看了眼时间",
                                           "瞄了一眼时间", "看看表", "看下表", "查看时间", "抬眼看时间", "抬头看时间",
                                           "看天气", "看看天气", "看一眼天气", "查看天气", "坐在", "坐着", "靠坐",
                                           "想想", "思考", "想事情", "聊天", "说说话", "陪着你",
                                           // literal "do nothing" phrases models sometimes emit as doing
                                           "noop", "none", "nothing", "无动作", "不做动作", "什么都不做", "什么也不做",
                                           "保持不动", "没事做"}) ||
                            has_any(dlow, {"没有", "不想", "不打算", "不用", "不必", "没打算", "不准备"}) ||
                            (has_any(dlow, {"回复用户", "回复问题", "回复一下"}) && !has_payload);

    if (is_get_up) {
        if (!in_bed) add("noop", "", json{{"observation", "你已经不在床上了。"}});
        else add("get_up");
    } else if (is_sleep) {
        if (jbool(body, "asleep", false)) {
            add("noop", "", json{{"observation", "你已经睡着了（待机中）。"}});
        } else {
            // `in_bed` may be true while awake (woken by thunder/phone/insomnia or
            // after `休息`): trying to sleep again is allowed once preconditions pass.
            std::vector<std::string> miss;
            if (scene != "home") miss.push_back("回家");
            else {
                if (door_open) miss.push_back("关门");
                if (shoes_on) miss.push_back("换鞋");
                if (!face_washed) miss.push_back("洗脸");
                if (!teeth_brushed) miss.push_back("刷牙");
                if (location != "bedroom") miss.push_back("走到卧室床边");
            }
            if (!miss.empty()) {
                std::string desc;
                if (scene == "street") {
                    desc = "你行动的过程中突然发现自己还在街上：家门还没进、鞋还没换、脸还没洗、牙也还没刷，连卧室都没到——现在不能直接睡觉。先回家、换鞋、洗漱，再走到床边躺下。";
                    miss = {"回家", "换鞋", "洗脸", "刷牙", "走到卧室床边"};
                } else {
                    std::vector<std::string> need;
                    if (door_open) need.push_back("关门");
                    if (shoes_on) need.push_back("换鞋");
                    if (!face_washed || !teeth_brushed) need.push_back("洗脸刷牙");
                    if (location != "bedroom") need.push_back("走进卧室");
                    std::string need_text = need.empty() ? join(miss, "、") : join(need, "、");
                    desc = "你行动的过程中突然发现自己还没" + need_text + "——现在还站在" +
                           place_name(scene, location) + "，不能直接躺下睡觉。先把该做的做完，再走到床边躺下。";
                }
                blocked = true;
                scene_description = desc;
                missing = json::array();
                for (const auto& m : miss) missing.push_back(m);
            } else {
                // Put the phone down before sleeping if it is still in hand.
                if (phone_held) add("put_phone");
                add("sleep");
            }
        }
    } else if (is_eat) {
        if (scene != "home") {
            set_blocked("你还在外面，不能直接吃饭；先回家进厨房，再坐下吃饭。", {"回家/进厨房"});
        } else if (in_bed) {
            set_blocked("你还在床上，先下床再去厨房吃饭。", {"下床"});
        } else {
            add("eat");
        }
    } else if (is_walk) {
        if (in_bed) {
            set_blocked("你还在床上，先下床、换鞋出门，才能在路上走。", {"下床", "换鞋", "出门"});
        } else if (scene == "street") {
            add("walk_road");
        } else {
            add("put_on_shoes");
            add("open_door");
            add("go_out");
            add("walk_road");
        }
    } else if (is_go_out) {
        if (in_bed) {
            set_blocked("你还在床上，先下床、换鞋、开门才能出门。", {"下床", "换鞋", "开门"});
        } else if (scene == "street") {
            add("noop", "", json{{"observation", "你已经在街边了。"}});
        } else {
            add("put_on_shoes");
            add("open_door");
            add("go_out");
        }
    } else if (is_go_home) {
        if (scene == "home") {
            add("noop", "", json{{"observation", "你已经在家了。"}});
        } else {
            add("go_home");
            add("close_door");
            add("take_off_shoes");
        }
    } else if (is_phone_put) {
        add("put_phone");
    } else if (is_phone_look) {
        add("use_phone");  // self-contained: takes the phone first if needed
    } else if (is_phone_take) {
        add("take_phone");
    } else if (is_wash || is_brush) {
        if (scene != "home") {
            set_blocked("你还在外面，得先回家再到洗手间洗漱。", {"回家", "走到洗手间"});
        } else {
            add("move_to", "", json{{"location", "bathroom"}});
            if (is_wash) add("wash_face");
            if (is_brush || has_any(dlow, {"洗漱"})) add("brush_teeth");
        }
    } else if (is_shoes_off) {
        if (scene != "home") set_blocked("你还在外面，先回家到玄关再换鞋。", {"回家", "到玄关"});
        else {
            add("move_to", "", json{{"location", "door"}});
            add("take_off_shoes");
            // "脱鞋，走回卧室" style: one doing phrase may include the next immediate
            // movement; execute both coherently (still one immediate step over all).
            if (has_any(dlow, {"卧室", "房间", "床边", "床上", "bedroom", "bed"})) {
                add("move_to", "", json{{"location", "bedroom"}});
            }
        }
    } else if (is_shoes_on) {
        if (scene != "home") set_blocked("你已经在外面了；要穿鞋请先回家。", {"回家"});
        else { add("move_to", "", json{{"location", "door"}}); add("put_on_shoes"); }
    } else if (is_open_door) {
        if (scene != "home") set_blocked("门在屋里，先回家再到玄关开门。", {"回家"});
        else { add("move_to", "", json{{"location", "door"}}); add("open_door"); }
    } else if (is_close_door) {
        if (scene != "home") set_blocked("门在屋里，先回家再到玄关关门。", {"回家"});
        else { add("move_to", "", json{{"location", "door"}}); add("close_door"); }
    } else if (is_read) {
        if (scene != "home") set_blocked("你还在外面，先回家再到书桌旁看书。", {"回家"});
        else { add("move_to", "", json{{"location", "desk"}}); add("read"); }
    } else if (is_clean) {
        if (scene != "home") set_blocked("你还在外面，先回家再到厨房收拾。", {"回家"});
        else { add("move_to", "", json{{"location", "kitchen"}}); add("clean"); }
    } else if (is_cook) {
        if (scene != "home") set_blocked("你还在外面，先回家再到厨房做饭。", {"回家"});
        else { add("move_to", "", json{{"location", "kitchen"}}); add("cook"); }
    } else if (is_look) {
        add("look");
    } else if (is_rest || rest_prep) {
        if (scene != "home") set_blocked("你还在外面，先回家再到卧室休息。", {"回家"});
        else { add("move_to", "", json{{"location", "bedroom"}}); add("rest"); }
    } else if (is_answer_only || (is_neutral && !has_msg_verb && !(is_answer_only && has_payload))) {
        std::string note = "你回应着，没有做改变环境的动作。";
        if (has_any(dlow, {"noop", "none", "nothing", "无动作", "不做动作", "什么都不做", "什么也不做", "保持不动", "没事做"})) {
            note = "你没有做改变环境的动作。";
        } else if (has_any(dlow, {"待在", "待着", "留在", "站在原地", "坐在", "坐着", "靠坐"})) note = "你待在原地，没有走动。";
        else if (has_any(dlow, {"时间"})) note = "你留意了一下时间，环境没有变化。";
        else if (has_any(dlow, {"天气"})) note = "你留意了一下天气，环境没有变化。";
        else if (has_any(dlow, {"聊天", "说说话", "陪着你"})) note = "你陪着对方说话，没有改变环境。";
        add("noop", "", json{{"observation", note}});
    } else if (is_send) {
        json params = {{"content", after_colon(doing)}};
        if (has_any(dlow, {"qq", "qq上", "扣扣"})) params["channel"] = "qq";
        else if (has_any(dlow, {"微信", "wechat"})) params["channel"] = "wechat";
        else if (has_any(dlow, {"短信", "sms"})) params["channel"] = "sms";
        else params["channel"] = "web";
        add("send_message", "", params);
    } else if (has_any(dlow, {"去厨房", "到厨房", "走向厨房"})) {
        if (scene != "home") set_blocked("你还在外面，先回家。", {"回家"});
        else add("move_to", "", json{{"location", "kitchen"}});
    } else if (has_any(dlow, {"去卧室", "到卧室", "去床边", "回卧室", "回房间", "去房间", "到床上", "上床"})) {
        if (scene != "home") set_blocked("你还在外面，先回家。", {"回家"});
        else add("move_to", "", json{{"location", "bedroom"}});
    } else if (has_any(dlow, {"去洗手间", "去卫生间", "去厕所", "到洗手间", "去浴室"})) {
        if (scene != "home") set_blocked("你还在外面，先回家。", {"回家"});
        else add("move_to", "", json{{"location", "bathroom"}});
    } else if (has_any(dlow, {"去门口", "去玄关", "到门口", "走到门口"})) {
        if (scene != "home") set_blocked("你还在外面，先回家。", {"回家"});
        else add("move_to", "", json{{"location", "door"}});
    } else if (has_any(dlow, {"去书桌", "到书桌", "去桌边", "走到书桌"})) {
        if (scene != "home") set_blocked("你还在外面，先回家。", {"回家"});
        else add("move_to", "", json{{"location", "desk"}});
    } else if (is_phone_take || has_any(dlow, {"拿手机", "手机"})) {
        if (has_any(dlow, {"拿", "取", "拿起"})) add("take_phone");
        else add("use_phone");  // just "手机" → look at phone
    } else if (has_any(dlow, {"拿起", "拿", "取"}) && has_any(dlow, {"书", "鱼", "锅", "冰箱", "book", "fish", "pot"})) {
        std::string target = "book";
        if (has_any(dlow, {"鱼", "fish"})) target = "fridge_fish_01";
        else if (has_any(dlow, {"锅", "pot"})) target = "pot";
        add("take_item", target);
    } else if (has_any(dlow, {"放下", "放回", "放到", "放进", "放入", "搁"}) && has_any(dlow, {"书", "鱼", "锅", "book", "fish", "pot"})) {
        std::string target = "book";
        if (has_any(dlow, {"鱼", "fish"})) target = "fridge_fish_01";
        else if (has_any(dlow, {"书", "book"})) target = "book";
        else if (has_any(dlow, {"锅", "pot"})) target = "pot";
        json p = {{"target", target}};
        // Container keyword applies to any target except the pot itself ("把锅放下"
        // means put the pot on the desk, not inside itself).
        if (has_any(dlow, {"锅", "pot"}) && target != "pot") p["container"] = "pot";
        else if (has_any(dlow, {"冰箱", "fridge"})) p["container"] = "fridge";
        else p["container"] = "desk";
        add("put_item", target, p);
    } else if (has_any(dlow, {"窗外", "窗边", "窗台", "窗前", "window", "看看外面", "看外面", "望向外面"})) {
        // Harmless attention/observation phrases real models often emit ("望向窗外",
        // "走到窗边看看外面"): a look at the window never changes the environment.
        std::string nobs = in_bed ? "你躺在床上，望向窗外看了一会儿。"
                          : (has_any(dlow, {"走到窗", "走到窗前", "去窗边", "到窗边", "去窗台", "走到阳台", "走到阳台边"})
                                 ? "你走到窗边，看了看外面。"
                                 : "你望向窗外看了一会儿。");
        add("noop", "", json{{"observation", nobs}});
    } else if (has_any(dlow, {"躺在床上", "躺着", "继续躺", "躺一会", "躺会儿", "赖床"})) {
        if (in_bed) add("noop", "", json{{"observation", "你正躺在床上，没有起身。"}});
        else if (scene == "home") { add("move_to", "", json{{"location", "bedroom"}}); add("rest"); }
        else set_blocked("你还在外面，不能躺下；先回家到卧室。", {"回家", "走到卧室"});
    } else if (has_any(dlow, {"发呆", "愣神", "出神", "走神"})) {
        add("noop", "", json{{"observation", "你发了会儿呆，什么也没做。"}});
    } else if (has_any(dlow, {"注册道具", "注册"})) {
        // "注册道具：雨伞[@kitchen]" — optional @location for direct tool calls.
        std::string spec = after_colon(doing);
        std::string rname = spec;
        std::string rloc = location;
        size_t at = spec.rfind('@');
        if (at != std::string::npos) {
            std::string tail_loc = trim(spec.substr(at + 1));
            std::string head = trim(spec.substr(0, at));
            if (!tail_loc.empty() && !head.empty()) {
                rname = head;
                rloc = tail_loc;
            }
        }
        add("register_prop", "", json{{"name", rname}, {"location", rloc}});
    } else {
        unhandled = true;
        scene_description = "维护层没有匹配到需要改变环境的动作（“" + utf8_truncate(doing, 40) + "”）；环境保持不变：" + env_summary() + "。";
    }

    // If a specific tool was requested directly (maintenance_act tool=...), the
    // caller passes it encoded as doing text; handled by the planner above.

    // ---- blocked: no mutation, return a scene description -----------------
    if (blocked) {
        json blocked_action = {{"index", 0}, {"intent", "blocked"}, {"target", ""}, {"ok", false},
                               {"status", "blocked"}, {"blocked", true}, {"missing", missing},
                               {"observation", scene_description}, {"error", ""},
                               {"effects", json::object()}, {"action_id", nullptr}, {"ledger_status", "blocked"}};
        action_results.push_back(blocked_action);
        warnings.push_back("maintenance_blocked");
        world_update = scene_description;
        json env_now = surroundings_locked(false);
        if (roleplay) restore_env_snapshot(rp_snapshot);  // viewing env may materialize anchors
        EventInput me;
        me.topic = "maintenance_result";
        me.producer = "maintenance";
        me.thread_id = thread_id;
        me.roleplay = roleplay;
        me.payload = {{"thought", utf8_truncate(thought, 600)}, {"doing", utf8_truncate(doing, 200)},
                      {"blocked", true}, {"unhandled", false}, {"missing", missing},
                      {"simulated", roleplay}, {"tools", json::array()}, {"world_update", world_update},
                      {"scene_description", scene_description},
                      {"environment", {{"position", env_now["position"]}, {"summary", env_now["summary"]},
                                       {"time", env_now.value("time", json(nullptr))}}},
                      {"action_ids", json::array()}, {"prop_ids", json::array()}};
        json mev = events_.append(me);
        event_ids.push_back(mev["id"]);
        maintenance_out = {{"ok", false}, {"blocked", true}, {"unhandled", false}, {"doing", doing},
                           {"thought", thought}, {"missing", missing}, {"tools", json::array()},
                           {"world_update", world_update}, {"scene_description", scene_description},
                           {"event_id", mev["id"]}, {"environment", env_now},
                           {"simulated", roleplay}, {"roleplay", roleplay}};
        return maintenance_out;
    }

    // ---- helpers used by tool execution -----------------------------------
    auto emit_prop_event = [&](const std::string& sc, const json& added, const std::string& reason) {
        if (!added.is_array() || added.empty()) return;
        EventInput pe;
        pe.topic = "prop_registered";
        pe.producer = "maintenance";
        pe.thread_id = thread_id;
        pe.roleplay = roleplay;
        pe.payload = {{"scene", sc}, {"reason", reason}, {"props", added}};
        for (const auto& p : added) if (p.is_object()) prop_ids.push_back(jstr(p, "id", ""));
        json pev = events_.append(pe);
        event_ids.push_back(pev["id"]);
    };

    auto add_world_event = [&](const std::string& intent, const std::string& target, const json& params,
                               const json& result, const std::string& tool_name) -> json {
        bool ok = jbool(result, "ok", false);
        std::string status = jstr(result, "status", ok ? "executed" : "failed");
        std::string error = jstr(result, "error", "");
        json act = ledger_.record("world", intent, target, params, status, result,
                                  result.value("effects", json::object()), thread_id, "maintenance", roleplay,
                                  {}, "", error);
        action_ids.push_back(act["id"]);
        int idx = static_cast<int>(action_results.size());
        EventInput we;
        we.topic = "world_action";
        we.producer = "maintenance";
        we.thread_id = thread_id;
        we.roleplay = roleplay;
        we.payload = {{"action_id", act["id"]}, {"index", idx}, {"intent", intent}, {"target", target},
                      {"params", params}, {"status", status}, {"ok", ok},
                      {"simulated", jbool(result, "simulated", false)}, {"roleplay", roleplay},
                      {"effects", result.value("effects", json::object())},
                      {"observation", jstr(result, "observation", "")}, {"error", error},
                      {"tool", tool_name}};
        json wev = events_.append(we);
        event_ids.push_back(wev["id"]);
        std::string obs = jstr(result, "observation", "");
        if (ok && !roleplay && !obs.empty()) {
            EventInput wo;
            wo.topic = "world_observed";
            wo.producer = "maintenance";
            wo.thread_id = thread_id;
            wo.cues = extract_cues(obs);
            wo.payload = {{"action_id", act["id"]}, {"intent", intent}, {"target", target},
                          {"observation", obs}, {"source", "maintenance"}};
            event_ids.push_back(events_.append(wo)["id"]);
        }
        action_results.push_back({{"index", idx}, {"intent", intent}, {"target", target}, {"ok", ok},
                                  {"status", status}, {"simulated", jbool(result, "simulated", false)},
                                  {"roleplay", roleplay}, {"effects", result.value("effects", json::object())},
                                  {"observation", obs}, {"error", error}, {"action_id", act["id"]},
                                  {"ledger_status", status}, {"tool", tool_name}, {"kind", "world"}});
        executed_actions.push_back({{"intent", intent}, {"target", target}, {"params", params},
                                    {"kind", "world"}, {"tool", tool_name},
                                    {"simulated", jbool(result, "simulated", false) || roleplay}});
        if (!ok) {
            ++actions_failed;
            warnings.push_back("action_failed:" + intent);
        }
        return result;
    };

    auto run_world = [&](const std::string& tool_name, const std::string& intent, const std::string& target,
                         const json& params) -> json {
        // Roleplay: WorldStore returns a simulated result and does not mutate the
        // world/phone tables; maintenance snapshots/restores its own env tables.
        json r = execute_action_locked(intent, target, params, thread_id, "maintenance", roleplay);
        for (const auto& e : r.value("delivered_event_ids", json::array())) {
            if (e.is_string()) event_ids.push_back(e.get<std::string>());
        }
        return add_world_event(intent, target, params, r, tool_name);
    };

    auto add_maint_result = [&](const std::string& tool, const std::string& target, const json& params,
                                bool ok, const json& effects, const std::string& observation,
                                const std::string& error = "") -> json {
        int idx = static_cast<int>(action_results.size());
        json res = {{"ok", ok}, {"status", ok ? "executed" : "failed"}, {"tool", tool},
                    {"intent", tool}, {"target", target}, {"params", params},
                    {"effects", effects}, {"observation", observation}, {"error", error}};
        json act = ledger_.record("maintenance", tool, target, params, ok ? "executed" : "failed",
                                  res, effects, thread_id, "maintenance", roleplay, {}, "", error);
        action_ids.push_back(act["id"]);
        EventInput me;
        me.topic = "maintenance_action";
        me.producer = "maintenance";
        me.thread_id = thread_id;
        me.roleplay = roleplay;
        me.payload = {{"action_id", act["id"]}, {"tool", tool}, {"target", target}, {"params", params},
                      {"status", ok ? "executed" : "failed"}, {"ok", ok}, {"effects", effects},
                      {"observation", observation}, {"error", error}};
        json mev = events_.append(me);
        event_ids.push_back(mev["id"]);
        action_results.push_back({{"index", idx}, {"intent", tool}, {"target", target}, {"ok", ok},
                                  {"status", ok ? "executed" : "failed"}, {"simulated", roleplay},
                                  {"roleplay", roleplay}, {"effects", effects}, {"observation", observation},
                                  {"error", error}, {"action_id", act["id"]}, {"ledger_status", ok ? "executed" : "failed"},
                                  {"tool", tool}, {"kind", "maintenance"}});
        executed_actions.push_back({{"intent", tool}, {"target", target}, {"params", params},
                                    {"kind", "maintenance"}, {"tool", tool}, {"simulated", roleplay}});
        return res;
    };

    auto set_phone_screen = [&](const std::string& screen, const std::string& app, const std::string& title,
                                const json& lines) {
        json p = phone_object(db_);
        json st = p.value("state", json::object());
        if (!st.is_object()) st = json::object();
        st["screen"] = screen;
        st["app"] = app;
        st["screen_title"] = title;
        st["screen_lines"] = lines;
        st["screen_updated_at"] = now_iso();
        save_phone_state(db_, st);
        body["phone_screen"] = screen;
    };

    auto mark_take = [&](const std::string& item) {
        body["holding"] = item;
    };
    auto mark_put = [&]() { body["holding"] = nullptr; };

    // ---- execute tools ----------------------------------------------------
    bool tool_failed = false;
    for (const auto& t : tools) {
        tool_names.push_back(t.name);
        std::string obs;
        json effects = json::object();
        bool ok = true;
        if (t.name == "noop") {
            obs = jstr(t.params, "observation", "环境没有变化。");
            add_maint_result("noop", "", t.params, true, json::object(), obs);
        } else if (t.name == "move_to") {
            std::string to = jstr(t.params, "location", "room");
            if (scene != "home") { ok = false; obs = "你还在外面，不能在家里移动。"; }
            else if (to != "room" && to != "desk" && to != "kitchen" && to != "bedroom" && to != "door" && to != "bathroom") {
                ok = false; obs = "没有这个地方：" + to;
            } else {
                location = to;
                if (jbool(body, "in_bed", false)) {
                    // Getting up/moving around means leaving the bed.
                    body["in_bed"] = false;
                    body["awake_reason"] = "";
                }
                obs = "走到了" + place_name(scene, location) + "。";
                effects = {{"location", location}};
            }
            add_maint_result("move_to", location, t.params, ok, effects, obs, ok ? "" : obs);
        } else if (t.name == "put_on_shoes") {
            if (scene != "home") { ok = false; obs = "你还在外面，不能回家穿鞋。"; }
            else { body["shoes_on"] = true; mark_put(); obs = "在玄关换上了鞋，准备出门。"; effects = {{"shoes_on", true}}; }
            add_maint_result("put_on_shoes", "shoes", t.params, ok, effects, obs, ok ? "" : obs);
        } else if (t.name == "take_off_shoes") {
            if (scene != "home") { ok = false; obs = "你还在外面，先回家到玄关再换鞋。"; }
            else { body["shoes_on"] = false; obs = "在玄关换了鞋，把鞋放回鞋柜。"; effects = {{"shoes_on", false}}; }
            add_maint_result("take_off_shoes", "shoes", t.params, ok, effects, obs, ok ? "" : obs);
        } else if (t.name == "open_door") {
            if (scene != "home") { ok = false; obs = "门在屋里，你还在外面。"; }
            else { body["door_open"] = true; obs = "打开了家门。"; effects = {{"door_open", true}}; }
            add_maint_result("open_door", "door", t.params, ok, effects, obs, ok ? "" : obs);
        } else if (t.name == "close_door") {
            if (scene != "home") { ok = false; obs = "门在屋里，你还在外面。"; }
            else { body["door_open"] = false; obs = "关好了家门。"; effects = {{"door_open", false}}; }
            add_maint_result("close_door", "door", t.params, ok, effects, obs, ok ? "" : obs);
        } else if (t.name == "go_out") {
            if (scene != "home") { ok = false; obs = "你已经在外面了。"; }
            else if (!jbool(body, "shoes_on", false)) { ok = false; obs = "还没穿鞋，不能出门。"; }
            else if (!jbool(body, "door_open", false)) { ok = false; obs = "门还关着，先开门。"; }
            else if (jbool(body, "in_bed", false)) { ok = false; obs = "你还在床上，先下床。"; }
            else {
                scene = "street";
                location = "sidewalk";
                body["in_bed"] = false;
                json added = ensure_props(db_, "street");
                emit_prop_event("street", added, "go_out");
                obs = "推门出去，来到街边。";
                effects = {{"scene", scene}, {"location", location}, {"props_registered", added}};
            }
            add_maint_result("go_out", "street", t.params, ok, effects, obs, ok ? "" : obs);
        } else if (t.name == "walk_road") {
            if (scene != "street") { ok = false; obs = "你还没出门，不能在路上走。"; }
            else {
                json added = ensure_props(db_, "street");
                emit_prop_event("street", added, "walk_road");
                location = "road";
                obs = "走在路上：脚下是路面，旁边有人行道、电线杆、路灯和斑马线。";
                effects = {{"location", "road"}, {"props_registered", added}};
            }
            add_maint_result("walk_road", "road", t.params, ok, effects, obs, ok ? "" : obs);
        } else if (t.name == "go_home") {
            if (scene != "street") { ok = false; obs = "你已经在家了。"; }
            else {
                scene = "home";
                location = "door";
                body["in_bed"] = false;
                json added = ensure_props(db_, "home");
                emit_prop_event("home", added, "go_home");
                obs = "回到了家里，站在玄关。";
                effects = {{"scene", "home"}, {"location", "door"}};
            }
            add_maint_result("go_home", "home", t.params, ok, effects, obs, ok ? "" : obs);
        } else if (t.name == "wash_face") {
            if (scene != "home") { ok = false; obs = "你还在外面，得先回家。"; }
            else {
                location = "bathroom";
                body["face_washed"] = true;
                obs = "在洗手台前洗了把脸，清醒了不少。";
                effects = {{"face_washed", true}};
            }
            add_maint_result("wash_face", "sink", t.params, ok, effects, obs, ok ? "" : obs);
        } else if (t.name == "brush_teeth") {
            if (scene != "home") { ok = false; obs = "你还在外面，得先回家。"; }
            else {
                location = "bathroom";
                body["teeth_brushed"] = true;
                obs = "认真刷了牙。";
                effects = {{"teeth_brushed", true}};
            }
            add_maint_result("brush_teeth", "toothbrush", t.params, ok, effects, obs, ok ? "" : obs);
        } else if (t.name == "take_phone") {
            json ph = phone_object(db_);
            if (jstr(ph, "location", "") == "held") {
                obs = "手机已经在手上了。";
                if (!(body.contains("holding") && body["holding"].is_string() && !jstr(body, "holding", "").empty())) {
                    mark_take("phone");
                }
                add_maint_result("take_phone", "phone", t.params, true, json{{"already_held", true}}, obs);
            } else {
                json r = run_world("take_phone", "take", "phone", json::object());
                ok = jbool(r, "ok", false);
                obs = jstr(r, "observation", "");
                if (ok) {
                    mark_take("phone");
                    body["phone_screen"] = "on";
                }
            }
        } else if (t.name == "use_phone") {
            json ph = phone_object(db_);
            if (jstr(ph, "location", "") != "held") {
                // Real-world feel: reaching for the phone is part of "看手机".
                json tr = run_world("take_phone", "take", "phone", json::object());
                if (!jbool(tr, "ok", false)) {
                    ok = false; obs = "手机拿不起来，得先看看手机在哪。";
                    add_maint_result("use_phone", "phone", t.params, ok, json::object(), obs, obs);
                } else {
                    mark_take("phone");
                    body["phone_screen"] = "on";
                }
            }
            if (ok) {
                json r = run_world("phone_look", "phone_look", "phone", json::object());
                ok = jbool(r, "ok", false);
                if (ok) {
                    int unanswered = static_cast<int>(db_.scalar_int("SELECT COUNT(*) AS n FROM phone_messages WHERE status='delivered'"));
                    int pending = static_cast<int>(db_.scalar_int("SELECT COUNT(*) AS n FROM phone_messages WHERE status='pending'"));
                    std::string screen = "home";
                    std::string app;
                    json lines = json::array();
                    if (unanswered > 0 || pending > 0) {
                        screen = "chat";
                        auto rows = db_.query("SELECT * FROM phone_messages WHERE status IN ('delivered','pending') ORDER BY rowid DESC LIMIT 4");
                        for (const auto& m : rows) {
                            std::string sender = jstr(m, "sender", jstr(m, "user_id", "?"));
                            if (app.empty()) app = jstr(m, "platform", "消息") + "·" + sender;
                            lines.push_back("[" + jstr(m, "platform", "?") + "·" + sender + "] " + utf8_truncate(jstr(m, "content", ""), 70));
                        }
                    } else {
                        lines = json::array({"QQ", "微信", "相机", "设置"});
                    }
                    std::string title = screen == "chat" ? ("聊天（" + app + "，" + std::to_string(unanswered + pending) + " 条待处理）") : "主屏";
                    set_phone_screen(screen, app, title, lines);
                    mark_take("phone");
                    obs = "手机屏幕：" + title + "；" + (screen == "chat" ? "看到了新消息。" : "没有新消息。");
                    effects = {{"screen", screen}, {"app", app}, {"screen_title", title}, {"screen_lines", lines}};
                    add_maint_result("use_phone", "phone", t.params, true, effects, obs);
                } else {
                    add_maint_result("use_phone", "phone", t.params, false, json::object(), "手机屏幕没能亮起来。", "phone_look failed");
                }
            }
        } else if (t.name == "put_phone") {
            if (jstr(phone_object(db_), "location", "") != "held") {
                obs = "手机本来就不在手上。";
                add_maint_result("put_phone", "phone", t.params, true, json{{"already_put", true}}, obs);
            } else {
                json r = run_world("put_phone", "put", "phone", json{{"container", "desk"}});
                ok = jbool(r, "ok", false);
                obs = jstr(r, "observation", "");
                if (ok) {
                    set_phone_screen("home", "", "主屏", json::array());
                    mark_put();
                    body["phone_screen"] = "home";
                }
            }
        } else if (t.name == "eat") {
            if (scene != "home") { ok = false; obs = "你还在外面，不能吃饭。"; }
            else if (jbool(body, "in_bed", false)) { ok = false; obs = "你还在床上，先下床。"; }
            else {
                location = "kitchen";
                json fish = world_.get_object("fridge_fish_01").value_or(json(nullptr));
                json fridge = world_.get_object("fridge").value_or(json(nullptr));
                bool fish_in_fridge = false;
                if (fridge.is_object() && fridge.contains("inventory") && fridge["inventory"].is_array()) {
                    for (const auto& x : fridge["inventory"]) if (x == "fridge_fish_01") fish_in_fridge = true;
                }
                bool fish_in_pot = fish.is_object() && jstr(fish, "location", "") == "pot";
                std::string how = "在厨房简单吃了点东西";
                if (fish_in_fridge) {
                    json cr = run_world("cook", "cook", "pot", json::object());
                    if (jbool(cr, "ok", false)) {
                        how = "把鱼做好，在餐桌旁吃了饭";
                        run_world("clean", "clean", "pot", json::object());
                    } else {
                        how = "在厨房吃了点东西（鱼没做成）";
                    }
                } else if (fish_in_pot) {
                    how = "把锅里的鱼吃了，在餐桌旁吃了饭";
                    run_world("clean", "clean", "pot", json::object());
                }
                body["ate"] = true;
                body["in_bed"] = false;
                obs = how + "；餐桌、碗筷都摆好了。";
                effects = {{"ate", true}, {"location", "kitchen"}, {"props", json::array({"dining_table", "bowl", "chopsticks"})}};
                add_maint_result("eat", "dining_table", t.params, true, effects, obs);
            }
            if (!ok) add_maint_result("eat", "dining_table", t.params, false, json::object(), obs, obs);
        } else if (t.name == "sleep") {
            // Planner already prechecked; double-check here for direct tool calls.
            bool ready = scene == "home" && !jbool(body, "shoes_on", false) && jbool(body, "face_washed", false) &&
                         jbool(body, "teeth_brushed", false) && !jbool(body, "door_open", false) &&
                         location == "bedroom";
            if (!ready) {
                ok = false;
                obs = "睡前准备还没完成：需要在家、换鞋、洗脸、刷牙、关门并走到卧室床边。";
                add_maint_result("sleep", "bed", t.params, false, json::object(), obs, obs);
            } else {
                // Consciousness decided sleep; maintenance layer now owns the loop:
                // stand by until morning, evaluate grounded night events, update world.
                location = "bedroom";
                body["in_bed"] = true;
                body["asleep"] = true;
                body["awake_reason"] = "";
                save_agent(db_, scene, location, body);
                daylog_record(db_, cfg_, "sleep", "躺下睡觉");
                sleep_info = standby_sleep_locked(thread_id, roleplay, event_ids);
                obs = jstr(sleep_info, "world_update", "");
                effects = sleep_info.value("effects", json::object());
                add_maint_result("sleep", "bed", t.params, true, effects, obs);
                reload_agent();
            }
        } else if (t.name == "get_up") {
            body["in_bed"] = false;
            body["asleep"] = false;
            body["awake_reason"] = "";
            location = "bedroom";
            obs = "从床上起来，走到床边。";
            effects = {{"in_bed", false}};
            add_maint_result("get_up", "bed", t.params, true, effects, obs);
        } else if (t.name == "read") {
            json r = run_world("read", "read", "book", json::object());
            ok = jbool(r, "ok", false);
            obs = jstr(r, "observation", obs);
            if (!ok) add_maint_result("read", "book", t.params, false, json::object(), obs, obs);
        } else if (t.name == "clean") {
            json r = run_world("clean", "clean", "pot", json::object());
            ok = jbool(r, "ok", false);
            obs = jstr(r, "observation", obs);
            if (!ok) add_maint_result("clean", "pot", t.params, false, json::object(), obs, obs);
        } else if (t.name == "cook") {
            json r = run_world("cook", "cook", "pot", json::object());
            ok = jbool(r, "ok", false);
            obs = jstr(r, "observation", obs);
            if (!ok) add_maint_result("cook", "pot", t.params, false, json::object(), obs, obs);
        } else if (t.name == "rest") {
            json r = run_world("rest", "rest", "bed", json::object());
            ok = jbool(r, "ok", false);
            obs = jstr(r, "observation", obs);
            if (ok) { body["in_bed"] = true; effects = {{"in_bed", true}}; }
            if (!ok) add_maint_result("rest", "bed", t.params, false, json::object(), obs, obs);
        } else if (t.name == "look") {
            json r = run_world("look", "look", "room", json::object());
            ok = jbool(r, "ok", false);
            obs = jstr(r, "observation", obs);
            if (!ok) add_maint_result("look", "room", t.params, false, json::object(), obs, obs);
        } else if (t.name == "take_item") {
            json r = run_world("take_item", "take", t.target, json::object());
            ok = jbool(r, "ok", false);
            obs = jstr(r, "observation", obs);
            if (ok) mark_take(t.target);
            if (!ok) add_maint_result("take_item", t.target, t.params, false, json::object(), obs, obs);
        } else if (t.name == "put_item") {
            std::string container = jstr(t.params, "container", "desk");
            json r = run_world("put_item", "put", t.target, json{{"container", container}});
            ok = jbool(r, "ok", false);
            obs = jstr(r, "observation", obs);
            if (ok) mark_put();
            if (!ok) add_maint_result("put_item", t.target, t.params, false, json::object(), obs, obs);
        } else if (t.name == "send_message") {
            std::string content = trim(jstr(t.params, "content", ""));
            if (content.empty()) content = "好的";
            std::string channel = jstr(t.params, "channel", "web");
            if (roleplay) {
                // Simulation only: do not enqueue real Outbox items.
                obs = "（角色扮演模拟）会把消息发到 " + channel + "：" + utf8_truncate(content, 40) + "（不真正入 Outbox）。";
                effects = {{"simulated", true}, {"channel", channel}};
                add_maint_result("send_message", channel, t.params, true, effects, obs);
            } else {
            bool replied = false;
            // "回复他/回复小林/回消息" replies to the latest delivered external
            // message via phone_reply; an explicit "回复用户/回你" targets the user
            // and goes through the generic Outbox (web→user) path instead.
            if (phone_held && has_any(dlow, {"回", "reply"}) && !has_any(dlow, {"发给", "告诉", "通知"}) &&
                !has_any(dlow, {"回复用户", "回用户", "回复你", "回你"})) {
                // Reply to the latest delivered external message via phone_reply → Outbox.
                auto msg = db_.one("SELECT * FROM phone_messages WHERE status='delivered' ORDER BY rowid DESC LIMIT 1");
                if (msg) {
                    json p = {{"content", content}, {"message_id", jstr(*msg, "id", "")}};
                    json r = run_world("send_message", "phone_reply", "phone", p);
                    ok = jbool(r, "ok", false);
                    obs = ok ? ("在手机上回复了 " + jstr(*msg, "sender", jstr(*msg, "user_id", "对方")) + "：" + utf8_truncate(content, 40)) : "回复失败。";
                    effects = r.value("effects", json::object());
                    replied = ok;
                    if (ok) {
                        // Refresh the phone screen after replying (replied messages are no
                        // longer "待回复"; the chat screen still lists the thread).
                        int un = static_cast<int>(db_.scalar_int("SELECT COUNT(*) AS n FROM phone_messages WHERE status='delivered'"));
                        int pe = static_cast<int>(db_.scalar_int("SELECT COUNT(*) AS n FROM phone_messages WHERE status='pending'"));
                        auto rows = db_.query("SELECT * FROM phone_messages WHERE status IN ('delivered','pending','replied') ORDER BY rowid DESC LIMIT 4");
                        json lines = json::array();
                        std::string app2;
                        for (const auto& m : rows) {
                            std::string sender = jstr(m, "sender", jstr(m, "user_id", "?"));
                            if (app2.empty()) app2 = jstr(m, "platform", "消息") + "·" + sender;
                            lines.push_back("[" + jstr(m, "platform", "?") + "·" + sender + "][" + jstr(m, "status", "") + "] " +
                                            utf8_truncate(jstr(m, "content", ""), 70));
                        }
                        std::string title = "聊天（" + app2 + "，" + std::to_string(un + pe) + " 条待处理）";
                        set_phone_screen("chat", app2, title, lines);
                        effects["screen"] = "chat";
                        effects["screen_title"] = title;
                    }
                    if (!ok) add_maint_result("send_message", "phone", t.params, false, json::object(), obs, obs);
                }
            }
            if (!replied) {
                std::string to = "user";
                // "给<recipient>发消息：..." / "发消息到qq给<recipient>：..." → recipient;
                // "给我..." or no 给-clause → the user.
                {
                    size_t gpos = doing.find("给");
                    size_t cpos = doing.find("：");
                    if (cpos == std::string::npos) cpos = doing.find(":");
                    size_t glen = std::string("给").size();
                    if (gpos != std::string::npos && (cpos == std::string::npos || gpos < cpos) &&
                        (cpos == std::string::npos || cpos > gpos + glen)) {
                        std::string seg = trim(doing.substr(gpos + glen, (cpos == std::string::npos ? doing.size() : cpos) - gpos - glen));
                        for (const char* suf : {"发消息", "发信息", "发个消息", "回消息", "回一句", "说"}) {
                            std::string s = suf;
                            if (ends_with(seg, s)) {
                                seg = trim(seg.substr(0, seg.size() - s.size()));
                                break;
                            }
                        }
                        if (!seg.empty() && seg.rfind("我", 0) != 0) to = seg;
                    }
                }
                if (to == "user" && has_any(dlow, {"小林"})) to = "小林";
                json target = {{"channel", channel}, {"to", to}};
                try {
                    json item = outbox_.enqueue(target, content, "reply", thread_id, "", {});
                    EventInput oe;
                    oe.topic = "outbox_enqueued";
                    oe.producer = "maintenance";
                    oe.thread_id = thread_id;
                    oe.payload = {{"outbox_id", item["id"]}, {"target", item["target"]}, {"content", item["content"]},
                                  {"kind", item["kind"]}, {"status", "pending"}, {"origin", "maintenance"}};
                    event_ids.push_back(events_.append(oe)["id"]);
                    outbox_items.push_back(item);
                    outbox_ids.push_back(item["id"]);
                    obs = "已把消息放进 Outbox（" + channel + "→" + to + "），等待通道适配器投递。";
                    effects = {{"outbox_id", item["id"]}, {"channel", channel}, {"to", to}};
                    add_maint_result("send_message", channel, t.params, true, effects, obs);
                } catch (const std::exception& e) {
                    warnings.push_back("outbox_invalid");
                    add_maint_result("send_message", channel, t.params, false, json::object(), "发消息失败。", e.what());
                }
            }
            }  // !roleplay
        } else if (t.name == "register_prop") {
            std::string name = jstr(t.params, "name", "道具");
            std::string loc = jstr(t.params, "location", location);
            std::string id = "dyn_" + std::to_string(static_cast<long long>(std::hash<std::string>{}(name + loc) % 1000000));
            json added = json::array();
            if (!db_.one("SELECT id FROM env_props WHERE id=?", json::array({id}))) {
                std::string now = now_iso();
                db_.exec("INSERT INTO env_props(id,scene,location,name,kind,fixed,state_json,registered_by,created_at,updated_at) "
                         "VALUES(?,?,?,?,?,?,?,?,?,?)",
                         json::array({id, scene, loc, name, "prop", 0, "{}", "maintenance", now, now}));
                added.push_back({{"id", id}, {"name", name}, {"kind", "prop"}, {"location", loc}, {"fixed", false}});
                emit_prop_event(scene, added, "register_prop");
            }
            obs = "注册了场景道具：" + name + "（" + place_name(scene, loc) + "）。";
            add_maint_result("register_prop", id, t.params, true, {{"prop", added}}, obs);
        } else {
            ok = false;
            obs = "未知维护工具：" + t.name;
            add_maint_result(t.name, t.target, t.params, ok, json::object(), obs, obs);
        }
        // Track whether this tool was recorded as a world action; for maintenance
        // tools add_maint_result already appended trace/obs. For world actions we
        // need the observation from the latest action_results entry.
        if (t.name == "noop" || t.name == "move_to" || t.name == "put_on_shoes" || t.name == "take_off_shoes" ||
            t.name == "open_door" || t.name == "close_door" || t.name == "go_out" || t.name == "walk_road" ||
            t.name == "go_home" || t.name == "wash_face" || t.name == "brush_teeth" || t.name == "eat" ||
            t.name == "sleep" || t.name == "get_up" || t.name == "send_message" || t.name == "register_prop") {
            if (!action_results.empty() && action_results.back().is_object()) {
                std::string o2 = jstr(action_results.back(), "observation", "");
                if (!o2.empty()) observations.push_back(o2);
            }
        } else {
            if (!action_results.empty() && action_results.back().is_object()) {
                std::string o2 = jstr(action_results.back(), "observation", "");
                if (!o2.empty()) observations.push_back(o2);
            }
        }
        json tr = {{"tool", t.name}, {"ok", ok}, {"observation", obs}};
        trace.push_back(tr);
        if (!ok) { tool_failed = true; break; }
        // Coherence: lying in bed only holds while in the bedroom. Moving to
        // another place (bathroom/kitchen/door/street) means getting out of bed
        // and clears the "awake in bed" reason.
        if (t.name != "sleep" && t.name != "rest" && location != "bedroom" && jbool(body, "in_bed", false)) {
            body["in_bed"] = false;
            body["awake_reason"] = "";
        }
        save_agent(db_, scene, location, body);
        if (t.name != "sleep") {
            // Time passes with each real action; record it in today's behavior log.
            daylog_record(db_, cfg_, t.name, obs);
            int mins = tool_minutes(t.name);
            if (mins > 0) envtime::clock_advance_minutes(db_, cfg_, mins);
        }
        // refresh held flag for later tools
        phone_held = jstr(phone_object(db_), "location", "") == "held";
        body = load_body(db_);
    }

    // Persist final agent state (even if a sequence ended early).
    save_agent(db_, scene, location, body);

    // Roleplay is simulation only: roll back the layered environment (agent,
    // props, clock/weather/sleep/daylog/rng, phone state) so nothing in the
    // real world changed; world_update still describes the simulated result.
    if (roleplay) restore_env_snapshot(rp_snapshot);

    // ---- world update + maintenance_result event --------------------------
    std::string joined = join_obs(observations);
    // For an unhandled phrase, keep the explanatory "环境没有变化" description as
    // the visible world_update; scene_description carries the current env summary.
    world_update = (unhandled && !scene_description.empty()) ? scene_description : (joined.empty() ? "环境没有明显变化。" : joined);
    json env_now = surroundings_locked(roleplay ? false : true);
    if (roleplay) restore_env_snapshot(rp_snapshot);  // env reads materialize anchors/clock; keep DB pristine
    scene_description = env_now.value("summary", "");
    EventInput me;
    me.topic = "maintenance_result";
    me.producer = "maintenance";
    me.thread_id = thread_id;
    me.roleplay = roleplay;
    me.payload = {{"thought", utf8_truncate(thought, 600)}, {"doing", utf8_truncate(doing, 200)},
                  {"blocked", false}, {"unhandled", unhandled},
                  {"missing", json::array()}, {"simulated", roleplay},
                  {"tools", tool_list_json(tools)},
                  {"world_update", world_update}, {"scene_description", scene_description},
                  {"environment", {{"position", env_now["position"]}, {"summary", env_now["summary"]},
                                   {"time", env_now["time"]}}},
                  {"action_ids", action_ids}, {"prop_ids", prop_ids}};
    if (sleep_info.is_object()) me.payload["sleep"] = sleep_info;
    json mev = events_.append(me);
    event_ids.push_back(mev["id"]);
    if (unhandled) warnings.push_back("maintenance_unhandled");

    maintenance_out = {{"ok", !unhandled && !tool_failed}, {"blocked", false}, {"unhandled", unhandled},
                       {"doing", doing}, {"thought", thought}, {"missing", json::array()},
                       {"tools", tool_list_json(tools)}, {"world_update", world_update},
                       {"scene_description", scene_description}, {"event_id", mev["id"]},
                       {"environment", env_now}, {"simulated", roleplay}, {"roleplay", roleplay}};
    if (sleep_info.is_object()) {
        sleep_info["simulated"] = roleplay;
        maintenance_out["sleep"] = sleep_info;
    }
    return maintenance_out;
}

// Direct maintenance tool call for UI / tests / human debugging. This is the
// maintenance layer's own tool surface; the consciousness prompt never sees it.
json PersonHub::maintenance_act(const json& body) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    if (jbool(body, "reset", false)) {
        db_.exec("DELETE FROM env_props");
        db_.exec("DELETE FROM env_agent");
        db_.exec("DELETE FROM env_kv");
        ensure_agent(db_);
        // Reset clears layered env state only (legacy world/phone tables are not
        // reset). Keep the re-seeded agent coherent with the phone's real
        // location/screen: a held phone stays in hand (holding/phone_screen).
        json rb = load_body(db_);
        json ph = phone_object(db_);
        json pst = ph.value("state", json::object());
        if (!pst.is_object()) pst = json::object();
        rb["holding"] = (jstr(ph, "location", "") == "held") ? json("phone") : json(nullptr);
        rb["phone_screen"] = jstr(pst, "screen", "home");
        save_agent(db_, "home", "room", rb);
        // Never trigger a network weather sync from a reset call.
        return json{{"ok", true}, {"reset", true}, {"environment", surroundings_locked(false)}};
    }
    auto bs = [&](const char* k) -> std::string {
        if (!body.is_object() || !body.contains(k) || !body[k].is_string()) return "";
        return trim(body[k].get<std::string>());
    };
    std::string doing = bs("doing");
    std::string tool = bs("tool");
    json params = body.contains("params") && body["params"].is_object() ? body["params"] : json::object();
    // Maintenance-level time/weather control tools (direct calls only; the
    // consciousness planner never emits these).
    if (tool == "advance_time" || tool == "sync_weather" || tool == "set_clock") {
        json tbody = json::object();
        if (tool == "advance_time") {
            if (params.contains("minutes") && !params["minutes"].is_number()) {
                throw ApiError(400, "bad_request", "minutes must be a number");
            }
            int minutes = static_cast<int>(std::lround(jnum(params, "minutes", 0.0)));
            if (minutes < 0) throw ApiError(400, "bad_request", "minutes must be >= 0");
            if (minutes > 7 * 24 * 60) minutes = 7 * 24 * 60;
            envtime::clock_advance_minutes(db_, cfg_, minutes);
            json env = surroundings_locked(false);
            return json{{"ok", true}, {"tool", tool}, {"minutes", minutes},
                        {"time", env["time"]}, {"environment", env}};
        }
        if (tool == "set_clock") {
            std::string dt = jstr(params, "datetime", "");
            if (!envtime::clock_set(db_, cfg_, dt)) {
                throw ApiError(400, "bad_request", "invalid datetime; expected 'YYYY-MM-DD HH:MM'");
            }
            json env = surroundings_locked(false);
            return json{{"ok", true}, {"tool", tool}, {"time", env["time"]}, {"environment", env}};
        }
        json w = envtime::weather_refresh(db_, cfg_);
        json env = surroundings_locked(false);
        return json{{"ok", jbool(w, "synced", false)}, {"tool", tool}, {"weather", w}, {"environment", env}};
    }
    if (doing.empty() && !tool.empty()) {
        static const std::map<std::string, std::string> map = {
            {"take_phone", "拿起手机"}, {"use_phone", "看手机"}, {"put_phone", "放下手机"},
            {"sleep", "睡觉"}, {"get_up", "起床"}, {"eat", "吃饭"}, {"walk_road", "走在路上"},
            {"go_out", "出门"}, {"go_home", "回家"}, {"wash_face", "洗脸"}, {"brush_teeth", "刷牙"},
            {"take_off_shoes", "换鞋"}, {"put_on_shoes", "穿鞋"}, {"open_door", "开门"},
            {"close_door", "关门"}, {"read", "看书"}, {"clean", "打扫"}, {"cook", "做饭"},
            {"rest", "休息"}, {"look", "环顾四周"}, {"register_prop", "注册道具"},
            {"take_item", "拿起 " + jstr(params, "target", "书")},
            {"put_item", "放下 " + jstr(params, "target", "书")},
            {"send_message", "发消息：" + jstr(params, "content", "好")},
        };
        auto it = map.find(tool);
        if (it == map.end()) throw ApiError(400, "bad_request", "unknown maintenance tool: " + tool);
        doing = it->second;
        if (tool == "send_message") {
            // Preserve channel/to params of the direct tool call in the doing text
            // (the planner reads channel/to from keywords and the 给<to> clause).
            std::string content = trim(jstr(params, "content", ""));
            if (content.empty()) content = "好的";
            std::string ch = to_lower_ascii(trim(jstr(params, "channel", "web")));
            std::string prefix = "发消息";
            if (ch == "qq" || ch == "qq上") prefix += "到qq";
            else if (ch == "wechat" || ch == "微信") prefix += "到微信";
            else if (ch == "sms" || ch == "短信") prefix += "到短信";
            std::string to = trim(jstr(params, "to", "user"));
            if (!to.empty() && to != "user" && to != "我") prefix += "给" + to;
            doing = prefix + "：" + content;
        } else if (tool == "put_item") {
            std::string tgt = trim(jstr(params, "target", "book"));
            std::string cn = (tgt == "fridge_fish_01" || tgt == "fish") ? "鱼" : (tgt == "pot" ? "锅" : "书");
            std::string cont = trim(jstr(params, "container", "desk"));
            if (cont == "pot") doing = "把" + cn + "放进锅";
            else if (cont == "fridge") doing = "把" + cn + "放回冰箱";
            else doing = "把" + cn + "放下";
        } else if (tool == "register_prop") {
            std::string name = trim(jstr(params, "name", ""));
            if (name.empty()) name = "道具";
            std::string loc = trim(jstr(params, "location", ""));
            doing = "注册道具：" + name + (loc.empty() ? "" : "@" + loc);
        } else if (tool == "take_item") {
            std::string tgt = trim(jstr(params, "target", "book"));
            std::string cn = (tgt == "fridge_fish_01" || tgt == "fish") ? "鱼" : (tgt == "pot" ? "锅" : "书");
            doing = "拿起" + cn;
        }
    }
    if (doing.empty()) throw ApiError(400, "bad_request", "doing or tool is required");
    std::string thread_id = bs("thread_id");
    bool roleplay = jbool(body, "roleplay", false);
    std::vector<std::string> event_ids;
    std::vector<std::string> warnings;
    json action_results = json::array();
    json executed_actions = json::array();
    std::vector<std::string> action_ids;
    json outbox_items = json::array();
    json outbox_ids = json::array();
    int actions_failed = 0;
    json mout;
    json res = maintenance_execute_locked(doing, bs("thought"), thread_id, roleplay,
                                          event_ids, warnings, action_results, executed_actions, action_ids,
                                          outbox_items, outbox_ids, actions_failed, mout);
    json eids = json::array();
    for (const auto& e : event_ids) eids.push_back(e);
    return json{{"ok", jbool(res, "ok", false)}, {"blocked", jbool(res, "blocked", false)},
                {"unhandled", jbool(res, "unhandled", false)}, {"doing", doing},
                {"missing", res.value("missing", json::array())},
                {"tools", res.value("tools", json::array())},
                {"world_update", jstr(res, "world_update", "")},
                {"scene_description", jstr(res, "scene_description", "")},
                {"environment", res.value("environment", json::object())},
                {"actions", executed_actions}, {"action_results", action_results},
                {"outbox", outbox_items}, {"warnings", warnings}, {"event_ids", eids},
                {"time", res.value("environment", json::object()).value("time", json(nullptr))},
                {"sleep", res.value("sleep", json(nullptr))},
                {"maintenance", res}};
}

}  // namespace galaxy
