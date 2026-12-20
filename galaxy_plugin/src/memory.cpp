#include "memory.hpp"

#include <algorithm>
#include <set>
#include <unordered_set>

namespace galaxy {

namespace {

bool is_punct_char(const std::string& c) {
    static const std::unordered_set<std::string> p = {
        "，", "。", "！", "？", "、", "；", "：", ",", ".", "!", "?", ";", ":", " ", "\t", "\n", "\r",
        "“", "”", "‘", "’", "「", "」", "『", "』", "《", "》", "（", "）", "(", ")"};
    return p.count(c) > 0;
}

std::string strip_edges(const std::string& raw, const std::string& extra_chars = "") {
    auto chars = utf8_chars(trim(raw));
    auto is_extra = [&](const std::string& c) {
        return !extra_chars.empty() && extra_chars.find(c) != std::string::npos;
    };
    size_t a = 0, b = chars.size();
    while (a < b && (is_punct_char(chars[a]) || is_extra(chars[a]))) ++a;
    while (b > a && (is_punct_char(chars[b - 1]) || is_extra(chars[b - 1]))) --b;
    std::string out;
    for (size_t i = a; i < b; ++i) out += chars[i];
    return out;
}

bool ends_with_question(const std::string& text) {
    auto chars = utf8_chars(trim(text));
    while (!chars.empty() && (is_punct_char(chars.back()) || chars.back() == " ")) chars.pop_back();
    if (chars.empty()) return false;
    return chars.back() == "吗";
}

bool is_question(const std::string& text) {
    if (text.find('?') != std::string::npos || text.find("？") != std::string::npos) return true;
    for (const auto& w : {"什么", "怎么", "为什么", "哪个", "哪些", "多少", "是否", "能不能", "可不可以", "记得吗"}) {
        if (text.find(w) != std::string::npos) return true;
    }
    return ends_with_question(text);
}

bool is_hypothetical(const std::string& text) {
    for (const auto& w : {"假设", "如果", "比如", "假如", "想象", "可能", "打算", "准备", "计划",
                          "明天", "后天", "将会", "假装", "扮演", "剧情", "小说"}) {
        if (text.find(w) != std::string::npos) return true;
    }
    return false;
}

std::pair<size_t, std::string> find_any(const std::string& text, const std::vector<std::string>& words) {
    size_t best = std::string::npos;
    std::string kw;
    for (const auto& w : words) {
        size_t p = text.find(w);
        if (p != std::string::npos && (best == std::string::npos || p < best)) {
            best = p;
            kw = w;
        }
    }
    return {best, kw};
}

std::string capture_name(const std::string& suffix) {
    auto chars = utf8_chars(suffix);
    std::string out;
    for (const auto& c : chars) {
        unsigned char c0 = static_cast<unsigned char>(c[0]);
        uint32_t cp = 0;
        if (c0 < 0x80) cp = c0;
        else if ((c0 & 0xE0) == 0xC0 && c.size() >= 2) cp = ((c0 & 0x1F) << 6) | (static_cast<unsigned char>(c[1]) & 0x3F);
        else if ((c0 & 0xF0) == 0xE0 && c.size() >= 3)
            cp = ((c0 & 0x0F) << 12) | ((static_cast<unsigned char>(c[1]) & 0x3F) << 6) | (static_cast<unsigned char>(c[2]) & 0x3F);
        else if ((c0 & 0xF8) == 0xF0 && c.size() >= 4)
            cp = ((c0 & 0x07) << 18) | ((static_cast<unsigned char>(c[1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(c[2]) & 0x3F) << 6) | (static_cast<unsigned char>(c[3]) & 0x3F);
        bool ok = is_cjk_cp(cp) || (c0 < 0x80 && std::isalnum(c0)) || c == "·";
        if (!ok) break;
        out += c;
        if (utf8_len(out) >= 16) break;
    }
    return out;
}

std::unordered_set<std::string> gram_set(const std::string& text) {
    std::string cleaned;
    for (const auto& c : utf8_chars(to_lower_ascii(text))) {
        if (is_punct_char(c)) continue;
        cleaned += c;
    }
    auto chars = utf8_chars(cleaned);
    std::unordered_set<std::string> out;
    for (size_t i = 0; i + 1 < chars.size(); ++i) out.insert(chars[i] + chars[i + 1]);
    return out;
}

std::string lower_utf8_ascii(const std::string& s) { return to_lower_ascii(s); }

}  // namespace

bool is_sensitive_text(const std::string& text) {
    std::string low = to_lower_ascii(text);
    for (const auto& w : {"密码", "密钥", "口令", "验证码", "身份证", "银行卡"}) {
        if (low.find(w) != std::string::npos) return true;
    }
    for (const auto& w : {"token", "api key", "api_key", "apikey", "sk-", "password", "secret"}) {
        if (low.find(w) != std::string::npos) return true;
    }
    return false;
}

std::vector<json> extract_memories(const std::string& raw, bool roleplay) {
    std::string text = trim(raw);
    std::vector<json> out;
    if (text.empty() || roleplay || is_sensitive_text(text) || looks_roleplay(text)) return out;
    if (is_question(text) || is_hypothetical(text)) return out;

    // "记住/记一下/记下/帮我记" → episode
    {
        auto [pos, kw] = find_any(text, {"记住", "记一下", "记下", "帮我记"});
        if (pos != std::string::npos) {
            std::string rest = text.substr(pos + kw.size());
            std::string gist = strip_edges(rest, "：:，, ");
            if (utf8_len(gist) >= 2) {
                out.push_back({{"kind", "episode"}, {"gist", utf8_truncate(gist, 200)}, {"detail", ""},
                               {"cues", json::array()}, {"epistemic", "user_said"}});
            }
        }
    }
    // name
    {
        auto [pos, kw] = find_any(text, {"我叫", "我的名字是", "名字叫"});
        if (pos != std::string::npos) {
            std::string name = capture_name(text.substr(pos + kw.size()));
            if (!name.empty()) {
                out.push_back({{"kind", "claim"}, {"gist", "用户的名字是" + name}, {"detail", ""},
                               {"cues", json::array({name, "名字"})}, {"epistemic", "user_said"}});
            }
        }
    }
    // preference
    {
        auto [pos, kw] = find_any(text, {"喜欢", "讨厌"});
        if (pos != std::string::npos) {
            size_t wo = text.find("我");
            if (wo != std::string::npos && wo < pos) {
                std::string suffix = text.substr(pos + kw.size());
                auto chars = utf8_chars(suffix);
                std::string obj;
                for (const auto& c : chars) {
                    if (is_punct_char(c)) break;
                    obj += c;
                    if (utf8_len(obj) >= 24) break;
                }
                obj = trim(obj);
                while (starts_with(obj, "了")) obj = obj.substr(3);
                if (!obj.empty()) {
                    out.push_back({{"kind", "preference"}, {"gist", utf8_truncate(text, 160)}, {"detail", obj},
                                   {"cues", json::array({obj})}, {"epistemic", "user_said"}});
                }
            }
        }
    }
    // activity fallback
    if (out.empty()) {
        for (const auto& w : {"昨天", "今天", "前天", "昨晚", "今早", "刚才", "最近", "上周", "周末", "上午", "下午", "晚上"}) {
            if (text.find(w) != std::string::npos && utf8_len(text) >= 4) {
                out.push_back({{"kind", "episode"}, {"gist", utf8_truncate(text, 200)}, {"detail", ""},
                               {"cues", json::array()}, {"epistemic", "user_said"}});
                break;
            }
        }
    }
    return out;
}

json MemoryStore::row_to_json(const json& row) {
    json d = row;
    d["cues"] = jload(jstr(d, "cues_json", "[]"), json::array());
    d.erase("cues_json");
    d["metadata"] = jload(jstr(d, "metadata_json", "{}"), json::object());
    d.erase("metadata_json");
    d["roleplay"] = jbool(d["metadata"], "roleplay", false);
    d["tombstone"] = jbool(d, "tombstone", false);
    return d;
}

json MemoryStore::remember(const std::string& kind, const std::string& raw_gist, const std::string& raw_detail,
                           const std::vector<std::string>& cues, const std::string& thread_id,
                           const std::string& source, const std::string& epistemic, bool roleplay,
                           const json& metadata, const std::string& valid_from, const std::string& valid_to) {
    std::string gist = trim(raw_gist);
    std::string detail = trim(raw_detail);
    if (gist.empty()) throw std::invalid_argument("memory gist is required");
    if (is_sensitive_text(gist) || is_sensitive_text(detail)) throw std::invalid_argument("refusing to store sensitive content");
    std::string mid = new_id("mem");
    std::string now = now_iso();
    auto extracted = extract_cues(gist + " " + detail, cues);
    json meta = metadata.is_object() ? metadata : json::object();
    meta["roleplay"] = roleplay;
    db.exec("INSERT INTO memory(id,kind,thread_id,gist,detail,cues_json,source,epistemic,status,valid_from,valid_to,created_at,updated_at,metadata_json) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            json::array({mid, kind.empty() ? "episode" : kind, thread_id.empty() ? json(nullptr) : json(thread_id),
                         utf8_truncate(gist, 400), utf8_truncate(detail, 1000), jdump(json(extracted)),
                         source.empty() ? "user_said" : source, epistemic.empty() ? "user_said" : epistemic,
                         "active", valid_from.empty() ? json(now) : json(valid_from),
                         valid_to.empty() ? json(nullptr) : json(valid_to), now, now, jdump(meta)}));
    return get(mid).value_or(json::object());
}

std::optional<json> MemoryStore::get(const std::string& id) {
    auto row = db.one("SELECT * FROM memory WHERE id=?", json::array({id}));
    if (!row) return std::nullopt;
    return row_to_json(*row);
}

std::optional<json> MemoryStore::find_duplicate(const std::string& raw_gist, const std::string& thread_id, bool roleplay) {
    std::string gist = trim(raw_gist);
    if (gist.empty()) return std::nullopt;
    auto rows = db.query("SELECT * FROM memory WHERE status='active' AND tombstone=0 AND gist=?", json::array({gist}));
    for (const auto& r : rows) {
        json item = row_to_json(r);
        std::string tid = item.value("thread_id", json(nullptr)).is_null() ? "" : item.value("thread_id", "");
        bool rp = item.value("roleplay", false);
        if (tid == thread_id && rp == roleplay) return item;
    }
    return std::nullopt;
}

std::vector<json> MemoryStore::list(const std::string& thread_id, bool include_deleted, int limit, const std::string& kind) {
    if (limit <= 0) limit = 100;
    if (limit > 500) limit = 500;
    std::string sql = "SELECT * FROM memory WHERE 1=1";
    json params = json::array();
    if (!thread_id.empty()) {
        sql += " AND (thread_id=? OR thread_id IS NULL)";
        params.push_back(thread_id);
    }
    if (!include_deleted) sql += " AND status='active' AND tombstone=0";
    if (!kind.empty()) {
        sql += " AND kind=?";
        params.push_back(kind);
    }
    sql += " ORDER BY rowid DESC LIMIT ?";
    params.push_back(limit);
    auto rows = db.query(sql, params);
    std::vector<json> out;
    for (const auto& r : rows) out.push_back(row_to_json(r));
    return out;
}

json MemoryStore::search(const std::string& raw_query, const std::vector<std::string>& provided_cues,
                         const std::string& thread_id, int limit, bool allow_roleplay, bool allow_cross_thread,
                         double min_score) {
    std::string q = trim(raw_query);
    auto seed_cues = extract_cues(q, provided_cues);
    auto qgrams = gram_set(q);
    if (limit <= 0) limit = 5;
    if (limit > 50) limit = 50;
    auto rows = db.query("SELECT * FROM memory WHERE status='active' AND tombstone=0 ORDER BY rowid DESC LIMIT 500");
    std::vector<json> scored;
    for (const auto& r : rows) {
        json item = row_to_json(r);
        bool rp = item.value("roleplay", false);
        if (rp && !allow_roleplay) continue;
        std::string tid = item.value("thread_id", json(nullptr)).is_null() ? "" : item.value("thread_id", "");
        if (!thread_id.empty() && !tid.empty() && tid != thread_id && !allow_cross_thread) continue;
        std::string text = item.value("gist", "") + " " + item.value("detail", "");
        std::string text_l = lower_utf8_ascii(text);
        json item_cues = item.value("cues", json::array());
        if (!item_cues.is_array()) item_cues = json::array();
        for (const auto& c : extract_cues(text)) item_cues.push_back(c);
        json exact = json::array();
        int cue_hits = 0;
        for (const auto& c : seed_cues) {
            std::string cl = lower_utf8_ascii(c);
            bool in_text = text_l.find(cl) != std::string::npos;
            bool in_cues = false;
            for (const auto& ic : item_cues) {
                if (ic.is_string() && lower_utf8_ascii(ic.get<std::string>()).find(cl) != std::string::npos) {
                    in_cues = true;
                    break;
                }
            }
            if (in_text || in_cues) ++cue_hits;
            if (in_text) exact.push_back(c);
        }
        auto grams = gram_set(text);
        int overlap = 0;
        for (const auto& g : qgrams) {
            if (grams.count(g)) ++overlap;
        }
        // A thread bonus alone must never make an unrelated memory relevant:
        // cues/grams are the retrieval seed; the thread is only a tie-breaker.
        if (cue_hits == 0 && overlap == 0) continue;
        double score = 0.0;
        if (cue_hits > 0) score += std::min(0.65, 0.22 * cue_hits);
        if (overlap > 0) score += std::min(0.25, 0.045 * overlap);
        if (!thread_id.empty() && tid == thread_id) score += 0.18;
        std::string kind = item.value("kind", "");
        if ((kind == "claim" || kind == "preference") && !exact.empty()) score += 0.08;
        if (seed_cues.empty() && qgrams.empty()) score = 0.0;
        if (score >= min_score) {
            item["score"] = round4(std::min(1.0, score));
            item["matched_cues"] = exact;
            scored.push_back(item);
        }
    }
    std::sort(scored.begin(), scored.end(), [](const json& a, const json& b) {
        double sa = a.value("score", 0.0), sb = b.value("score", 0.0);
        if (sa != sb) return sa > sb;
        return a.value("created_at", "") > b.value("created_at", "");
    });
    json ignored = json::array();
    for (const auto& c : seed_cues) {
        std::string cl = lower_utf8_ascii(c);
        bool found = false;
        for (const auto& item : scored) {
            if (lower_utf8_ascii(item.value("gist", "") + " " + item.value("detail", "")).find(cl) != std::string::npos) {
                found = true;
                break;
            }
            if (item.contains("matched_cues") && item["matched_cues"].is_array()) {
                for (const auto& mc : item["matched_cues"]) {
                    if (mc.is_string() && lower_utf8_ascii(mc.get<std::string>()) == cl) {
                        found = true;
                        break;
                    }
                }
            }
            if (found) break;
        }
        if (!found && ignored.size() < 8) ignored.push_back(c);
    }
    json items = json::array();
    for (size_t i = 0; i < scored.size() && static_cast<int>(i) < limit; ++i) items.push_back(scored[i]);
    return json{{"query", q}, {"cues", seed_cues}, {"items", items}, {"ignored_cues", ignored},
                {"total", scored.size()}, {"allow_roleplay", allow_roleplay},
                {"allow_cross_thread", allow_cross_thread}};
}

json MemoryStore::forget(const std::string& id, const std::string& reason) {
    auto row = db.one("SELECT * FROM memory WHERE id=?", json::array({id}));
    if (!row) throw std::invalid_argument("memory not found");
    std::string now = now_iso();
    json meta = jload(jstr(*row, "metadata_json", "{}"), json::object());
    if (!meta.is_object()) meta = json::object();
    meta["forget_reason"] = reason;
    db.exec("UPDATE memory SET status='deleted', deleted_at=?, updated_at=?, tombstone=1, metadata_json=? WHERE id=?",
            json::array({now, now, jdump(meta), id}));
    return json{{"ok", true}, {"id", id}, {"status", "deleted"}, {"tombstone", true}};
}

json MemoryStore::correct(const std::string& id, const std::optional<std::string>& gist,
                          const std::optional<std::string>& detail,
                          const std::optional<std::vector<std::string>>& cues,
                          const std::vector<std::string>& evidence) {
    auto row = db.one("SELECT * FROM memory WHERE id=?", json::array({id}));
    if (!row) throw std::invalid_argument("memory not found");
    if (gist.has_value() && is_sensitive_text(*gist)) throw std::invalid_argument("refusing to store sensitive content");
    if (detail.has_value() && is_sensitive_text(*detail)) throw std::invalid_argument("refusing to store sensitive content");
    json old = row_to_json(*row);
    std::string new_gist = gist.has_value() ? *gist : old.value("gist", "");
    std::string new_detail = detail.has_value() ? *detail : old.value("detail", "");
    std::vector<std::string> new_cues;
    if (cues.has_value()) new_cues = *cues;
    else new_cues = extract_cues(new_gist + " " + new_detail);
    json meta = old.value("metadata", json::object());
    if (!meta.is_object()) meta = json::object();
    json corrections = meta.contains("corrections") && meta["corrections"].is_array() ? meta["corrections"] : json::array();
    corrections.push_back({{"at", now_iso()}, {"old_gist", old.value("gist", "")}, {"new_gist", new_gist},
                           {"evidence", evidence}});
    meta["corrections"] = corrections;
    db.exec("UPDATE memory SET gist=?, detail=?, cues_json=?, metadata_json=?, updated_at=? WHERE id=?",
            json::array({utf8_truncate(new_gist, 400), utf8_truncate(new_detail, 1000), jdump(json(new_cues)),
                         jdump(meta), now_iso(), id}));
    return json{{"ok", true}, {"id", id}, {"old", old}, {"new", get(id).value_or(json::object())}};
}

}  // namespace galaxy
