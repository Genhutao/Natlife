#include "l4_gate.hpp"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <map>
#include <set>
#include <sstream>

namespace galaxy {

namespace {

double clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }
double r4(double v) { return std::round(v * 10000.0) / 10000.0; }

std::string norm_cue(const std::string& s) { return to_lower_ascii(trim(s)); }

long long parse_iso_epoch(const std::string& s) {
    int Y = 0, M = 0, D = 0, h = 0, m = 0, sec = 0;
    if (std::sscanf(s.c_str(), "%d-%d-%dT%d:%d:%d", &Y, &M, &D, &h, &m, &sec) < 6) return 0;
    std::tm tm{};
    tm.tm_year = Y - 1900;
    tm.tm_mon = M - 1;
    tm.tm_mday = D;
    tm.tm_hour = h;
    tm.tm_min = m;
    tm.tm_sec = sec;
#ifdef _WIN32
    return static_cast<long long>(_mkgmtime(&tm));
#else
    return static_cast<long long>(timegm(&tm));
#endif
}

bool contains_any(const std::string& text, std::initializer_list<const char*> words) {
    for (const char* w : words) if (text.find(w) != std::string::npos) return true;
    return false;
}

struct Intake {
    double intensity = 0.15;
    bool explicit_recall = false;
    bool continue_marker = false;
};

Intake compute_intake(const std::string& text, const std::vector<std::string>& cues) {
    Intake in;
    std::string t = trim(text);
    in.explicit_recall = contains_any(t, {"记得", "还记得", "之前", "上次", "以前", "曾经", "那时", "回忆",
                                           "想起", "说过", "答应过", "我的", "我叫", "我喜欢", "我讨厌", "记住",
                                           "小时候", "当年", "那次"});
    in.continue_marker = contains_any(t, {"继续", "接着", "然后", "还有", "刚才", "回到", "还是说", "另外",
                                           "再说", "刚才说", "接着聊"});
    double emo = 0.0;
    struct W {
        const char* w;
        double weight;
    };
    static const W strong[] = {{"非常", 1.0}, {"特别", 1.0}, {"真的", 1.0}, {"必须", 1.0}, {"一定", 1.0},
                               {"受不了", 1.0}, {"崩溃", 1.0}, {"重要", 1.0}, {"关键", 1.0}, {"救命", 1.0},
                               {"很", 0.8}, {"太", 0.8}, {"最", 0.8}, {"急", 0.8}, {"马上", 0.8}, {"立刻", 0.8},
                               {"一直", 0.8}, {"总是", 0.8}, {"永远", 0.8}};
    static const W medium[] = {{"难过", 0.7}, {"伤心", 0.7}, {"痛苦", 0.7}, {"害怕", 0.7}, {"焦虑", 0.7},
                               {"紧张", 0.7}, {"生气", 0.7}, {"愤怒", 0.7}, {"喜欢", 0.7}, {"爱", 0.7},
                               {"讨厌", 0.7}, {"恨", 0.7}, {"想你", 0.7}, {"孤单", 0.7}, {"累", 0.6},
                               {"压力", 0.7}, {"委屈", 0.7}, {"担心", 0.7}, {"开心", 0.7}, {"高兴", 0.7},
                               {"感动", 0.7}, {"失望", 0.7}};
    static const W weak[] = {{"有点", 0.4}, {"稍微", 0.4}, {"一些", 0.3}, {"比较", 0.3}, {"还好", 0.3}};
    for (const auto& w : strong) if (t.find(w.w) != std::string::npos) emo += w.weight;
    for (const auto& w : medium) if (t.find(w.w) != std::string::npos) emo += w.weight;
    for (const auto& w : weak) if (t.find(w.w) != std::string::npos) emo += w.weight;
    int punct = 0;
    for (const auto& ch : utf8_chars(t)) {
        if (ch == "!" || ch == "！" || ch == "?" || ch == "？") ++punct;
    }
    double cue_spec = 0.0;
    for (const auto& c : cues) {
        bool digit = !c.empty();
        for (char ch : c) if (!(ch >= '0' && ch <= '9')) { digit = false; break; }
        if (digit && !c.empty()) cue_spec += 0.06;
    }
    in.intensity = clamp01(0.15 + std::min(0.55, emo * 0.20) + std::min(0.18, punct * 0.05) +
                           (in.explicit_recall ? 0.20 : 0.0) + std::min(0.12, cues.size() * 0.025) +
                           std::min(0.12, cue_spec) + std::min(0.10, utf8_len(t) / 500.0));
    return in;
}

std::string stage_for(bool high_power, double open, double persist) {
    if (!high_power) return open < 0.25 ? "L3-recovery" : "L4-opening";
    if (open < 0.45) return "L4-opening";
    // Tolerate float accumulation (1.9999 for two turns, 2.9999 for three).
    if (open < 0.68 || persist < 2.9) return "L4-open";
    return "L4-deep";
}

std::string mode_label(bool high_power) { return high_power ? "高功耗深思" : "低功耗表层"; }

}  // namespace

json L4Gate::prepare(const GateOptions& o, MemoryStore& memory) {
    const std::string tid = o.thread_id;
    const std::string now = now_iso();
    std::string text = trim(o.text);

    // Current cue set (dedup, normalized).
    std::vector<std::string> cur_cues;
    std::set<std::string> cur_set;
    for (const auto& c : o.cues) {
        std::string n = norm_cue(c);
        if (n.empty() || cur_set.count(n)) continue;
        cur_set.insert(n);
        cur_cues.push_back(n);
    }
    Intake intake = compute_intake(text, cur_cues);

    // Previous gate state.
    auto prev_row = db_.one("SELECT * FROM l4_gate WHERE thread_id=?", json::array({tid}));
    std::vector<std::string> prev_cues;
    if (prev_row && prev_row->contains("cues_json")) {
        json pc = jload(jstr(*prev_row, "cues_json", "[]"), json::array());
        if (pc.is_array()) for (const auto& c : pc) if (c.is_string()) prev_cues.push_back(norm_cue(c.get<std::string>()));
    }
    std::set<std::string> prev_set(prev_cues.begin(), prev_cues.end());
    double prev_open = prev_row ? jnum(*prev_row, "openness", 0.0) : 0.0;
    double prev_persist = prev_row ? jnum(*prev_row, "persistence", 0.0) : 0.0;
    std::string prev_circuit = prev_row ? jstr(*prev_row, "circuit", "low_power") : "low_power";
    std::string prev_topic = prev_row ? jstr(*prev_row, "topic_key", "") : "";
    int prev_turns = prev_row ? jint(*prev_row, "turn_count", 0) : 0;

    // Cue heat (link cue thread ↔ L4 gate): repeated cues stay hot, unused cues decay.
    struct Heat {
        double heat = 0.0;
        int hits = 0;
        std::string last_seen;
    };
    std::map<std::string, Heat> heat_map;
    for (const auto& r : db_.query("SELECT * FROM l4_cue_heat WHERE thread_id=?", json::array({tid}))) {
        std::string cue = norm_cue(jstr(r, "cue", ""));
        if (cue.empty()) continue;
        heat_map[cue] = {jnum(r, "heat", 0.0), jint(r, "hits", 0), jstr(r, "last_seen_at", "")};
    }
    for (const auto& c : cur_cues) {
        auto it = heat_map.find(c);
        double prev_heat = it != heat_map.end() ? it->second.heat : 0.0;
        int hits = it != heat_map.end() ? it->second.hits : 0;
        double heat = clamp01(prev_heat * 0.70 + 0.28 + 0.20 * intake.intensity + (intake.explicit_recall ? 0.10 : 0.0));
        heat_map[c] = {heat, hits + 1, now};
    }
    for (auto& [cue, h] : heat_map) {
        if (cur_set.count(cue)) continue;
        h.heat *= 0.68;
    }
    for (auto it = heat_map.begin(); it != heat_map.end();) {
        if (it->second.heat < 0.06 && !cur_set.count(it->first)) it = heat_map.erase(it);
        else ++it;
    }
    std::vector<std::pair<std::string, Heat>> hot_list;
    for (const auto& [cue, h] : heat_map) hot_list.push_back({cue, h});
    std::sort(hot_list.begin(), hot_list.end(), [](const auto& a, const auto& b) { return a.second.heat > b.second.heat; });
    // Display/active cues: keep human-readable cues (present in recent user text),
    // prefer longer phrases over their n-gram fragments, and drop substrings of a
    // hotter/longer selected cue. The raw cue set is still used for retrieval.
    std::string recent_text = text;
    for (const auto& r : db_.query("SELECT payload_json FROM events WHERE thread_id=? AND topic='user_message' ORDER BY rowid DESC LIMIT 8", json::array({tid}))) {
        json p = jload(jstr(r, "payload_json", "{}"), json::object());
        recent_text += " " + jstr(p, "text", "");
    }
    std::vector<std::pair<std::string, Heat>> display_candidates;
    for (const auto& [cue, h] : hot_list) {
        if (utf8_len(cue) < 2) continue;
        if (h.heat < 0.20 && !cur_set.count(cue)) continue;
        // Keep only cues that actually appear as a readable substring in the
        // current/recent user text; n-gram fragments that skip stop characters are
        // still used for retrieval but would look like noise in the UI/prompt.
        if (recent_text.find(cue) == std::string::npos) continue;
        display_candidates.push_back({cue, h});
    }
    std::sort(display_candidates.begin(), display_candidates.end(), [](const auto& a, const auto& b) {
        if (std::abs(a.second.heat - b.second.heat) > 1e-9) return a.second.heat > b.second.heat;
        return utf8_len(a.first) > utf8_len(b.first);
    });
    json active_cues = json::array();
    std::vector<std::string> selected;
    for (const auto& [cue, h] : display_candidates) {
        if (active_cues.size() >= 6) break;
        bool covered = false;
        for (const auto& sel : selected) {
            if (sel.find(cue) != std::string::npos && utf8_len(sel) > utf8_len(cue)) { covered = true; break; }
        }
        if (covered) continue;
        selected.push_back(cue);
        active_cues.push_back({{"cue", cue}, {"heat", r4(h.heat)}, {"hits", h.hits},
                               {"current", cur_set.count(cue) > 0}});
    }

    // Topic continuity: overlap with previous turn's cues, hot-cue recurrence, and
    // explicit continuation markers ("继续/接着/刚才…").
    double overlap = 0.0;
    if (!prev_cues.empty() && !cur_cues.empty()) {
        int inter = 0;
        for (const auto& c : cur_cues) if (prev_set.count(c)) ++inter;
        overlap = static_cast<double>(inter) / static_cast<double>(std::min(prev_cues.size(), cur_cues.size()));
    }
    int hot_recur = 0;
    for (const auto& [cue, h] : hot_list) {
        if (h.heat >= 0.45 && cur_set.count(cue)) ++hot_recur;
    }
    double continuity = std::max(overlap, hot_recur > 0 ? 0.45 + 0.10 * std::min(hot_recur, 3) : 0.0);
    if (intake.continue_marker && prev_row) continuity = std::max(continuity, 0.55);

    double gap_min = 0.0;
    if (prev_row) {
        long long prev_ts = parse_iso_epoch(jstr(*prev_row, "last_turn_at", ""));
        long long now_ts = static_cast<long long>(std::time(nullptr));
        if (prev_ts > 0 && now_ts >= prev_ts) gap_min = static_cast<double>(now_ts - prev_ts) / 60.0;
    }
    double gap_decay = std::exp(-gap_min / 180.0);
    gap_decay = std::max(0.15, std::min(1.0, gap_decay));

    bool topic_shift = false;
    if (prev_row) {
        bool no_overlap = !cur_cues.empty() && !prev_cues.empty() && overlap < 0.18;
        if (no_overlap && !intake.continue_marker && hot_recur == 0) topic_shift = true;
        if (gap_decay < 0.22) topic_shift = true;
    }

    // Persistence and gradual openness.
    double persist = 1.0;
    if (!prev_row) {
        persist = cur_cues.empty() ? 0.5 : 1.0;
    } else if (topic_shift) {
        persist = 1.0;
    } else if (cur_cues.empty() && !intake.continue_marker) {
        persist = std::min(12.0, prev_persist * 0.55 + 0.5);
    } else {
        persist = std::min(12.0, prev_persist * (0.55 + 0.45 * gap_decay) + 1.0 + (intake.continue_marker ? 0.5 : 0.0));
    }
    double persist_norm = std::min(1.0, persist / 5.0);
    double hot_avg = 0.0;
    int hot_n = 0;
    for (const auto& [cue, h] : hot_list) if (h.heat >= 0.40) { hot_avg += h.heat; ++hot_n; }
    if (hot_n) hot_avg /= hot_n;
    double target = clamp01(0.10 + 0.48 * persist_norm + 0.40 * intake.intensity +
                            (intake.explicit_recall ? 0.18 : 0.0) + 0.10 * hot_avg);

    double open = 0.0;
    if (!prev_row) {
        open = clamp01(0.14 + 0.30 * intake.intensity + (intake.explicit_recall ? 0.12 : 0.0));
        open = std::min(open, 0.48);
    } else if (topic_shift) {
        open = clamp01(prev_open * 0.28 + 0.10 + 0.15 * intake.intensity);
        open = std::min(open, 0.52);
    } else {
        double rate = 0.28 + 0.30 * intake.intensity + (intake.continue_marker ? 0.10 : 0.0);
        open = prev_open + (target - prev_open) * rate;
        open *= (0.72 + 0.28 * gap_decay);
        double cap = 0.40 + 0.12 * std::min(persist, 5.0);  // gradual: cannot deep-open in one turn
        open = std::min(open, cap);
    }
    open = r4(clamp01(open));

    bool high_power = false;
    // ">= 2 turns" uses 1.9 because two consecutive turns accumulate to ~1.9999.
    if (prev_row && prev_circuit == "high_power" && open >= 0.44 && persist >= 1.9) high_power = true;
    if ((open >= 0.52 && persist >= 1.9) || (intake.explicit_recall && intake.intensity >= 0.50 && persist >= 1.9) || open >= 0.72)
        high_power = true;
    if (topic_shift || persist < 1.5) high_power = false;
    std::string circuit = high_power ? "high_power" : "low_power";
    std::string stage = stage_for(high_power, open, persist);

    int gate_size = 1;
    int l3_quota = 1;
    int l4_quota = 0;
    if (!high_power) {
        gate_size = 1 + (open >= 0.30 ? 1 : 0) + (intake.intensity >= 0.55 ? 1 : 0);
        gate_size = std::max(1, std::min(3, gate_size));
        l3_quota = gate_size;
        l4_quota = 0;
    } else {
        gate_size = static_cast<int>(std::lround(2 + 6 * open + 1.2 * intake.intensity));
        gate_size = std::max(2, std::min(8, gate_size));
        l3_quota = std::max(1, gate_size / 2);
        l4_quota = gate_size - l3_quota;
    }
    double min_score = 0.42 - 0.30 * open;
    if (!high_power) min_score = std::max(0.24, min_score);
    double influence = r4(clamp01(open * (0.30 + 0.60 * intake.intensity)));

    std::string topic_key;
    {
        // Readable topic key from selected active cues (not stop-char n-grams).
        std::vector<std::string> chosen;
        for (const auto& c : active_cues) {
            if (!c.is_object()) continue;
            chosen.push_back(jstr(c, "cue", ""));
            if (chosen.size() >= 3) break;
        }
        if (chosen.empty()) chosen = cur_cues;
        for (size_t i = 0; i < chosen.size() && i < 3; ++i) {
            if (i) topic_key += "|";
            topic_key += chosen[i];
        }
    }
    std::string reason;
    if (!prev_row) {
        reason = "首轮话题：记忆入口半开，主要走 L3 表层恢复";
        if (high_power) reason = "首轮但强度/明确回忆很高：直接进入高功耗深思";
    } else if (topic_shift) {
        reason = "话题切换或间隔较久：入口回落，回到表层（L3），旧绑定衰减";
    } else if (intake.continue_marker && overlap < 0.3) {
        reason = "延续标记（继续/接着/刚才）：保持话题入口，逐渐打开";
    } else {
        std::ostringstream os;
        os << "话题持续第 " << static_cast<int>(std::lround(persist)) << " 轮（线索重叠 " << r4(overlap)
           << "，强度 " << r4(intake.intensity) << "）：";
        os << (high_power ? "高功耗回路打开，L4 绑定层启用" : "仍处低功耗表层，记忆只作背景影响");
        reason = os.str();
    }

    json state = {
        {"thread_id", tid},
        {"openness", open},
        {"stage", stage},
        {"circuit", circuit},
        {"mode_label", mode_label(high_power)},
        {"persistence", r4(persist)},
        {"intensity", r4(intake.intensity)},
        {"gate_size", gate_size},
        {"min_score", r4(min_score)},
        {"l3_quota", l3_quota},
        {"l4_quota", l4_quota},
        {"influence", influence},
        {"continuity", r4(continuity)},
        {"overlap", r4(overlap)},
        {"topic_key", topic_key},
        {"previous_openness", r4(prev_open)},
        {"previous_circuit", prev_circuit},
        {"turn_count", prev_turns + 1},
        {"explicit_recall", intake.explicit_recall},
        {"continue_marker", intake.continue_marker},
        {"topic_shift", topic_shift},
        {"gap_minutes", r4(gap_min)},
        {"active_cues", active_cues},
        {"reason", reason},
        {"l3_count", 0},
        {"l4_count", 0},
        {"admitted", 0},
        {"bound_total", 0},
        {"updated_at", now},
    };

    // Search cues: current cues + persistent hot cues (subconscious surfacing).
    std::vector<std::string> search_cues = cur_cues;
    int extra = 0;
    for (const auto& [cue, h] : hot_list) {
        if (extra >= 2) break;
        // A cue that was hot in the previous turn can still carry the topic as a
        // faint associative seed when the topic persists (subconscious surfacing),
        // even if the current sentence doesn't repeat it.
        if (h.heat >= 0.24 && !cur_set.count(cue) && persist >= 2.0) {
            search_cues.push_back(cue);
            ++extra;
        }
    }
    bool allow_rp = o.roleplay || o.allow_roleplay;
    json search = memory.search(text, search_cues, tid, 30, allow_rp, o.allow_cross_thread, 0.10);

    // Previous bindings.
    struct Bind {
        double strength = 0.0;
        int hits = 0;
        long long first_seq = 0, last_seq = 0;
        std::string via_cues = "[]";
    };
    std::map<std::string, Bind> bindings;
    for (const auto& r : db_.query("SELECT * FROM l4_bindings WHERE thread_id=?", json::array({tid}))) {
        Bind b;
        b.strength = jnum(r, "strength", 0.0);
        b.hits = jint(r, "hits", 0);
        b.first_seq = jint64(r, "first_seq", 0);
        b.last_seq = jint64(r, "last_seq", 0);
        b.via_cues = jstr(r, "via_cues_json", "[]");
        bindings[jstr(r, "memory_id", "")] = b;
    }

    // Candidate pool: search hits + previously bound memories (even if cues faded).
    struct Cand {
        json item;
        double score = 0.0;
        double binding = 0.0;
        double prev_strength = 0.0;
        int prev_hits = 0;
        bool from_binding = false;
        std::string via_cues;
    };
    std::map<std::string, Cand> pool;
    for (const auto& it : search.value("items", json::array())) {
        if (!it.is_object()) continue;
        std::string id = jstr(it, "id", "");
        if (id.empty()) continue;
        Cand c;
        c.item = it;
        c.score = jnum(it, "score", 0.0);
        auto bi = bindings.find(id);
        if (bi != bindings.end()) {
            c.prev_strength = bi->second.strength;
            c.prev_hits = bi->second.hits;
            c.via_cues = bi->second.via_cues;
        }
        pool[id] = c;
    }
    for (const auto& [id, b] : bindings) {
        if (b.strength < 0.20 || pool.count(id)) continue;
        auto mem = memory.get(id);
        if (!mem) continue;
        if (jbool(*mem, "roleplay", false) && !allow_rp) continue;
        if (!o.allow_cross_thread && !jstr(*mem, "thread_id", "").empty() && jstr(*mem, "thread_id", "") != tid) continue;
        Cand c;
        c.item = *mem;
        c.item["score"] = 0.0;
        c.item["matched_cues"] = json::array();
        c.score = 0.0;
        c.prev_strength = b.strength;
        c.prev_hits = b.hits;
        c.from_binding = true;
        c.via_cues = b.via_cues;
        pool[id] = c;
    }

    // Binding strength: cue relevance + gate openness + previous binding carry.
    for (auto& [id, c] : pool) {
        double relevance = clamp01(c.score / 0.55);
        double b = 0.48 * relevance + 0.30 * open + 0.22 * c.prev_strength;
        if (c.from_binding) b = std::max(b, c.prev_strength * 0.85 + 0.10 * open);
        json matched = c.item.value("matched_cues", json::array());
        if (matched.is_array() && !matched.empty()) b += 0.04;
        c.binding = r4(clamp01(b));
        if (c.from_binding) c.item["from_binding"] = true;
    }

    // Selection: low power = L3 recovery only; high power = L4 binding first
    // (strongest binding / carried bindings), then L3 surface recovery from the
    // remaining candidates. This lets a memory that was L3 surface recall move
    // into L4 binding as the gate opens.
    std::vector<std::pair<std::string, Cand>> cands;
    for (const auto& [id, c] : pool) cands.push_back({id, c});
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        if (std::abs(a.second.score - b.second.score) > 1e-9) return a.second.score > b.second.score;
        return a.second.binding > b.second.binding;
    });
    std::set<std::string> used;
    json l3 = json::array();
    json l4 = json::array();
    auto emit = [&](const std::pair<std::string, Cand>& p, const std::string& layer) {
        const std::string& id = p.first;
        const Cand& c = p.second;
        json it = c.item;
        it["layer"] = layer;
        it["binding_strength"] = c.binding;
        it["bound"] = layer == "L4" || c.prev_strength >= 0.30;
        it["influence"] = r4(clamp01(c.binding * ((layer == "L4" ? 0.5 : 0.4) + 0.5 * open)));
        it["via_cues"] = it.value("matched_cues", json::array());
        if (it["via_cues"].empty() && c.from_binding) it["via_cues"] = jload(c.via_cues, json::array());
        if (layer == "L4") l4.push_back(it);
        else l3.push_back(it);
        used.insert(id);
    };
    if (high_power && l4_quota > 0) {
        std::vector<std::pair<std::string, Cand>> l4c;
        for (const auto& p : cands) {
            const Cand& c = p.second;
            if (!c.from_binding && c.score < std::max(0.10, min_score * 0.55)) continue;
            if (c.binding < 0.28 && !c.from_binding) continue;
            l4c.push_back(p);
        }
        std::sort(l4c.begin(), l4c.end(), [](const auto& a, const auto& b) {
            if (std::abs(a.second.binding - b.second.binding) > 1e-9) return a.second.binding > b.second.binding;
            if (a.second.from_binding != b.second.from_binding) return a.second.from_binding > b.second.from_binding;
            return a.second.score > b.second.score;
        });
        for (const auto& p : l4c) {
            if (static_cast<int>(l4.size()) >= l4_quota) break;
            emit(p, "L4");
        }
        for (const auto& p : cands) {
            if (static_cast<int>(l3.size()) >= l3_quota) break;
            if (used.count(p.first) || p.second.from_binding) continue;
            if (p.second.score < std::max(0.12, min_score * 0.70)) continue;
            emit(p, "L3");
        }
    } else {
        for (const auto& p : cands) {
            if (static_cast<int>(l3.size()) >= l3_quota) break;
            if (p.second.from_binding) continue;
            if (p.second.score < std::max(0.12, min_score * 0.70)) continue;
            emit(p, "L3");
        }
    }

    json items = json::array();
    for (const auto& it : l3) items.push_back(it);
    for (const auto& it : l4) items.push_back(it);

    // Persist gate state, cue heat, and bindings (only for real turns).
    if (o.persist) {
        long long latest_seq = db_.scalar_int("SELECT COALESCE(MAX(rowid),0) FROM events WHERE thread_id=?", json::array({tid}));
        for (const auto& [cue, h] : heat_map) {
            db_.exec("INSERT INTO l4_cue_heat(thread_id,cue,heat,hits,last_seen_at,updated_at) VALUES(?,?,?,?,?,?) "
                     "ON CONFLICT(thread_id,cue) DO UPDATE SET heat=excluded.heat,hits=excluded.hits,"
                     "last_seen_at=excluded.last_seen_at,updated_at=excluded.updated_at",
                     json::array({tid, cue, r4(h.heat), h.hits, h.last_seen.empty() ? now : h.last_seen, now}));
        }
        // Delete cue heat rows that were decayed away in memory.
        auto existing_heat = db_.query("SELECT cue FROM l4_cue_heat WHERE thread_id=?", json::array({tid}));
        for (const auto& r : existing_heat) {
            std::string cue = jstr(r, "cue", "");
            if (!heat_map.count(cue)) db_.exec("DELETE FROM l4_cue_heat WHERE thread_id=? AND cue=?", json::array({tid, cue}));
        }
        // Upsert admitted bindings.
        for (const auto& it : items) {
            std::string id = jstr(it, "id", "");
            if (id.empty()) continue;
            double b = jnum(it, "binding_strength", 0.0);
            auto prev = bindings.find(id);
            int hits = (prev != bindings.end() ? prev->second.hits : 0) + 1;
            long long first_seq = prev != bindings.end() ? prev->second.first_seq : latest_seq;
            json via = it.value("via_cues", json::array());
            db_.exec("INSERT INTO l4_bindings(thread_id,memory_id,strength,hits,first_seq,last_seq,via_cues_json,updated_at) "
                     "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(thread_id,memory_id) DO UPDATE SET "
                     "strength=excluded.strength,hits=excluded.hits,last_seq=excluded.last_seq,"
                     "via_cues_json=excluded.via_cues_json,updated_at=excluded.updated_at",
                     json::array({tid, id, b, hits, first_seq, latest_seq, jdump(via), now}));
        }
        // Decay bindings not admitted this turn.
        for (const auto& [id, b] : bindings) {
            if (used.count(id)) continue;
            double ns = b.strength * 0.78;
            if (ns < 0.07) db_.exec("DELETE FROM l4_bindings WHERE thread_id=? AND memory_id=?", json::array({tid, id}));
            else db_.exec("UPDATE l4_bindings SET strength=?, updated_at=? WHERE thread_id=? AND memory_id=?",
                          json::array({r4(ns), now, tid, id}));
        }
        int bound_total = static_cast<int>(db_.scalar_int("SELECT COUNT(*) AS n FROM l4_bindings WHERE thread_id=? AND strength>=0.30", json::array({tid})));
        state["bound_total"] = bound_total;
        db_.exec("INSERT INTO l4_gate(thread_id,topic_key,cues_json,persistence,intensity,openness,stage,gate_size,turn_count,circuit,influence,active_cues_json,last_turn_at,meta_json,updated_at) "
                 "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(thread_id) DO UPDATE SET "
                 "topic_key=excluded.topic_key,cues_json=excluded.cues_json,persistence=excluded.persistence,"
                 "intensity=excluded.intensity,openness=excluded.openness,stage=excluded.stage,gate_size=excluded.gate_size,"
                 "turn_count=excluded.turn_count,circuit=excluded.circuit,influence=excluded.influence,"
                 "active_cues_json=excluded.active_cues_json,last_turn_at=excluded.last_turn_at,"
                 "meta_json=excluded.meta_json,updated_at=excluded.updated_at",
                 json::array({tid, topic_key, jdump(json(cur_cues)), r4(persist), r4(intake.intensity), open, stage,
                              gate_size, prev_turns + 1, circuit, influence, jdump(active_cues), now,
                              jdump(json{{"search_cues", search_cues}, {"overlap", r4(overlap)},
                                         {"continuity", r4(continuity)}, {"topic_shift", topic_shift},
                                         {"reason", reason}, {"l3_count", l3.size()}, {"l4_count", l4.size()},
                                         {"admitted", items.size()}, {"bound_ids", state.value("bound_ids", json::array())},
                                         {"min_score", r4(min_score)}, {"l3_quota", l3_quota}, {"l4_quota", l4_quota},
                                         {"explicit_recall", intake.explicit_recall}, {"continue_marker", intake.continue_marker}}), now}));
    } else {
        int bound_total = 0;
        for (const auto& [id, b] : bindings) if (b.strength >= 0.30) ++bound_total;
        state["bound_total"] = bound_total;
    }
    state["l3_count"] = static_cast<int>(l3.size());
    state["l4_count"] = static_cast<int>(l4.size());
    state["admitted"] = static_cast<int>(items.size());
    state["bound_ids"] = [&]() {
        json ids = json::array();
        for (const auto& it : items) if (jbool(it, "bound", false)) ids.push_back(it.value("id", ""));
        return ids;
    }();

    json mem_out = search;
    mem_out["items"] = items;
    mem_out["cues"] = search_cues;
    mem_out["l3"] = l3;
    mem_out["l4"] = l4;
    mem_out["l3_count"] = l3.size();
    mem_out["l4_count"] = l4.size();
    mem_out["gate"] = state;
    mem_out["total"] = items.size();
    mem_out["l3_recovery_note"] = "L3 恢复层：表层线索/近期关联；不一定已绑定。";
    mem_out["l4_binding_note"] = high_power
        ? "L4 绑定层：高功耗回路打开后逐渐绑定；仍是潜意识背景影响，不是每句必用。"
        : "低功耗表层：L4 绑定层暂未打开；记忆只作背景影响，不必引用。";

    json bound_list = json::array();
    for (const auto& it : items) {
        if (!jbool(it, "bound", false) && jstr(it, "layer", "") != "L4") continue;
        bound_list.push_back({{"memory_id", it.value("id", "")}, {"gist", utf8_truncate(jstr(it, "gist", ""), 140)},
                              {"layer", jstr(it, "layer", "")}, {"strength", it.value("binding_strength", 0.0)},
                              {"via_cues", it.value("via_cues", json::array())}});
    }
    return json{{"ok", true}, {"thread_id", tid}, {"preview", !o.persist}, {"state", state},
                {"memory_search", mem_out}, {"l3", l3}, {"l4", l4}, {"bound", bound_list},
                {"cues", cur_cues}, {"search_cues", search_cues}, {"active_cues", active_cues},
                {"reason", reason}};
}

json L4Gate::state(const std::string& thread_id) {
    std::string tid = trim(thread_id);
    std::optional<json> row;
    if (tid.empty()) {
        row = db_.one("SELECT * FROM l4_gate ORDER BY updated_at DESC, rowid DESC LIMIT 1");
        if (row) tid = jstr(*row, "thread_id", "");
    } else {
        row = db_.one("SELECT * FROM l4_gate WHERE thread_id=?", json::array({tid}));
    }
    if (!row) {
        return json{{"ok", true}, {"thread_id", tid.empty() ? json(nullptr) : json(tid)}, {"state", nullptr},
                    {"bindings", json::array()}, {"active_cues", json::array()},
                    {"note", "还没有 L4 门控记录；发起一次对话后开始累积话题持续性与线索热度。"}};
    }
    json active_cues = jload(jstr(*row, "active_cues_json", "[]"), json::array());
    json meta = jload(jstr(*row, "meta_json", "{}"), json::object());
    json state = {
        {"thread_id", tid},
        {"openness", jnum(*row, "openness", 0.0)},
        {"stage", jstr(*row, "stage", "L3-recovery")},
        {"circuit", jstr(*row, "circuit", "low_power")},
        {"mode_label", jstr(*row, "circuit", "low_power") == "high_power" ? "高功耗深思" : "低功耗表层"},
        {"persistence", jnum(*row, "persistence", 0.0)},
        {"intensity", jnum(*row, "intensity", 0.0)},
        {"gate_size", jint(*row, "gate_size", 1)},
        {"influence", jnum(*row, "influence", 0.0)},
        {"topic_key", jstr(*row, "topic_key", "")},
        {"turn_count", jint(*row, "turn_count", 0)},
        {"last_turn_at", jstr(*row, "last_turn_at", "")},
        {"updated_at", jstr(*row, "updated_at", "")},
        {"active_cues", active_cues},
        {"cues", jload(jstr(*row, "cues_json", "[]"), json::array())},
        {"meta", meta},
        {"reason", meta.value("reason", "")},
        {"continuity", meta.value("continuity", 0.0)},
        {"overlap", meta.value("overlap", 0.0)},
        {"topic_shift", meta.value("topic_shift", false)},
        {"l3_count", meta.value("l3_count", 0)},
        {"l4_count", meta.value("l4_count", 0)},
        {"admitted", meta.value("admitted", 0)},
        {"bound_ids", meta.value("bound_ids", json::array())},
        {"min_score", meta.value("min_score", 0.0)},
        {"l3_quota", meta.value("l3_quota", 0)},
        {"l4_quota", meta.value("l4_quota", 0)},
        {"explicit_recall", meta.value("explicit_recall", false)},
        {"continue_marker", meta.value("continue_marker", false)},
        {"note", "记忆入口随话题持续性与强度/线索热度逐渐打开；高/低功耗是过思考回路；多数话只走表层，记忆是背景影响。"},
    };
    json binds = json::array();
    for (const auto& r : db_.query("SELECT * FROM l4_bindings WHERE thread_id=? ORDER BY strength DESC LIMIT 20", json::array({tid}))) {
        std::string mid = jstr(r, "memory_id", "");
        auto mem = db_.one("SELECT gist,kind,thread_id,status FROM memory WHERE id=?", json::array({mid}));
        json b = {{"memory_id", mid}, {"strength", jnum(r, "strength", 0.0)}, {"hits", jint(r, "hits", 0)},
                  {"first_seq", jint64(r, "first_seq", 0)}, {"last_seq", jint64(r, "last_seq", 0)},
                  {"via_cues", jload(jstr(r, "via_cues_json", "[]"), json::array())},
                  {"updated_at", jstr(r, "updated_at", "")}};
        if (mem) {
            b["gist"] = jstr(*mem, "gist", "");
            b["kind"] = jstr(*mem, "kind", "");
            b["active"] = jstr(*mem, "status", "") == "active";
        } else {
            b["active"] = false;
        }
        binds.push_back(b);
    }
    int bound_n = 0;
    for (const auto& b : binds) if (b.value("strength", 0.0) >= 0.30) ++bound_n;
    state["bound_total"] = bound_n;
    return json{{"ok", true}, {"thread_id", tid}, {"state", state}, {"bindings", binds},
                {"active_cues", active_cues},
                {"note", "L3 恢复层=表层线索；L4 绑定层=高功耗回路下逐渐绑定的记忆；切换话题会回落并衰减。"}};
}

json L4Gate::reset(const std::string& thread_id) {
    std::string tid = trim(thread_id);
    if (tid.empty()) throw std::invalid_argument("thread_id is required");
    db_.exec("DELETE FROM l4_gate WHERE thread_id=?", json::array({tid}));
    db_.exec("DELETE FROM l4_bindings WHERE thread_id=?", json::array({tid}));
    db_.exec("DELETE FROM l4_cue_heat WHERE thread_id=?", json::array({tid}));
    return json{{"ok", true}, {"thread_id", tid}, {"reset", true}};
}

}  // namespace galaxy
