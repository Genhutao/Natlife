#include "events.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace galaxy {

namespace {

const std::unordered_set<std::string>& cue_stopwords() {
    static const std::unordered_set<std::string> s = {
        "什么", "怎么", "为什么", "这个", "那个", "一下", "帮我", "可以", "现在", "刚才", "我们",
        "你们", "他们", "自己", "一个", "一些", "就是", "还是", "然后", "但是", "因为", "所以",
        "没有", "知道", "记得", "告诉", "看看", "觉得", "应该", "需要", "不是", "是不是", "可以吗",
        "你好", "谢谢", "请问", "事情", "东西", "时候", "地方", "问题", "回答"};
    return s;
}

const std::unordered_set<std::string>& stop_chars() {
    static const std::unordered_set<std::string> s = [] {
        std::unordered_set<std::string> out;
        for (const auto& c : utf8_chars("我你他她它的了是在和与就都也很还又把这那有个吗呢吧啊呀嘛哦嗯请帮一下什么怎么为什么哪个哪些多少几时")) {
            out.insert(c);
        }
        return out;
    }();
    return s;
}

bool is_punct_char(const std::string& c) {
    static const std::unordered_set<std::string> p = {
        "，", "。", "！", "？", "、", "；", "：", ",", ".", "!", "?", ";", ":", " ", "\t", "\n", "\r",
        "\"", "'", "“", "”", "‘", "’", "「", "」", "『", "』", "《", "》", "（", "）", "(", ")"};
    return p.count(c) > 0;
}

std::string strip_punct(const std::string& raw) {
    auto chars = utf8_chars(trim(raw));
    size_t a = 0, b = chars.size();
    while (a < b && is_punct_char(chars[a])) ++a;
    while (b > a && is_punct_char(chars[b - 1])) --b;
    std::string out;
    for (size_t i = a; i < b; ++i) out += chars[i];
    return out;
}

bool is_ascii_alpha(unsigned char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_ascii_digit(unsigned char c) { return c >= '0' && c <= '9'; }

}  // namespace

std::vector<std::string> extract_cues(const std::string& text, const std::vector<std::string>& provided, int limit) {
    if (limit <= 0) limit = 16;
    std::vector<std::string> out;
    auto& stopwords = cue_stopwords();

    auto add = [&](const std::string& raw) {
        if (static_cast<int>(out.size()) >= limit) return;
        std::string value = strip_punct(raw);
        if (value.empty()) return;
        if (utf8_len(value) > 32) return;
        if (stopwords.count(value)) return;
        std::string lower = to_lower_ascii(value);
        for (const auto& x : out) {
            if (to_lower_ascii(x) == lower) return;
        }
        out.push_back(value);
    };

    for (const auto& c : provided) add(c);

    // quoted fragments: “...” "..." 「...」 『...』 《...》
    {
        auto chars = utf8_chars(text);
        std::unordered_map<std::string, std::string> pairs = {
            {"“", "”"}, {"\"", "\""}, {"「", "」"}, {"『", "』"}, {"《", "》"}};
        for (size_t i = 0; i < chars.size(); ++i) {
            auto it = pairs.find(chars[i]);
            if (it == pairs.end()) continue;
            std::string acc;
            size_t j = i + 1;
            for (; j < chars.size(); ++j) {
                if (chars[j] == it->second) break;
                acc += chars[j];
                if (utf8_len(acc) > 24) break;
            }
            if (j < chars.size() && chars[j] == it->second) {
                add(acc);
                i = j;
            }
        }
    }

    // ASCII words
    for (size_t i = 0; i < text.size();) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (is_ascii_alpha(c)) {
            size_t j = i + 1;
            while (j < text.size()) {
                unsigned char d = static_cast<unsigned char>(text[j]);
                if (is_ascii_alnum(static_cast<char>(d)) || d == '_' || d == '.' || d == '-') ++j;
                else break;
            }
            if (j - i >= 2 && j - i <= 25) add(text.substr(i, j - i));
            i = j;
        } else {
            ++i;
        }
    }

    // numbers
    for (size_t i = 0; i < text.size();) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (is_ascii_digit(c)) {
            size_t j = i + 1;
            while (j < text.size()) {
                unsigned char d = static_cast<unsigned char>(text[j]);
                if (is_ascii_digit(d) || d == ',' || d == '.') ++j;
                else break;
            }
            add(text.substr(i, j - i));
            i = j;
        } else {
            ++i;
        }
    }

    // Chinese chunks + n-grams
    {
        auto chars = utf8_chars(text);
        size_t i = 0;
        while (i < chars.size() && static_cast<int>(out.size()) < limit) {
            // decode codepoint for CJK detection
            uint32_t cp = 0;
            const std::string& ch = chars[i];
            unsigned char c0 = static_cast<unsigned char>(ch[0]);
            if (c0 < 0x80) cp = c0;
            else if ((c0 & 0xE0) == 0xC0 && ch.size() >= 2) cp = ((c0 & 0x1F) << 6) | (static_cast<unsigned char>(ch[1]) & 0x3F);
            else if ((c0 & 0xF0) == 0xE0 && ch.size() >= 3)
                cp = ((c0 & 0x0F) << 12) | ((static_cast<unsigned char>(ch[1]) & 0x3F) << 6) | (static_cast<unsigned char>(ch[2]) & 0x3F);
            else if ((c0 & 0xF8) == 0xF0 && ch.size() >= 4)
                cp = ((c0 & 0x07) << 18) | ((static_cast<unsigned char>(ch[1]) & 0x3F) << 12) |
                     ((static_cast<unsigned char>(ch[2]) & 0x3F) << 6) | (static_cast<unsigned char>(ch[3]) & 0x3F);
            if (!is_cjk_cp(cp)) {
                ++i;
                continue;
            }
            size_t j = i;
            std::string chunk;
            while (j < chars.size()) {
                const std::string& cj = chars[j];
                unsigned char d0 = static_cast<unsigned char>(cj[0]);
                uint32_t dcp = 0;
                if (d0 < 0x80) dcp = d0;
                else if ((d0 & 0xE0) == 0xC0 && cj.size() >= 2) dcp = ((d0 & 0x1F) << 6) | (static_cast<unsigned char>(cj[1]) & 0x3F);
                else if ((d0 & 0xF0) == 0xE0 && cj.size() >= 3)
                    dcp = ((d0 & 0x0F) << 12) | ((static_cast<unsigned char>(cj[1]) & 0x3F) << 6) | (static_cast<unsigned char>(cj[2]) & 0x3F);
                else if ((d0 & 0xF8) == 0xF0 && cj.size() >= 4)
                    dcp = ((d0 & 0x07) << 18) | ((static_cast<unsigned char>(cj[1]) & 0x3F) << 12) |
                          ((static_cast<unsigned char>(cj[2]) & 0x3F) << 6) | (static_cast<unsigned char>(cj[3]) & 0x3F);
                if (!is_cjk_cp(dcp)) break;
                chunk += cj;
                ++j;
            }
            size_t chunk_len = j - i;
            if (chunk_len >= 2) {
                if (chunk_len <= 6 && !stopwords.count(chunk)) add(chunk);
                std::string cleaned;
                for (size_t k = i; k < j; ++k) {
                    if (!stop_chars().count(chars[k])) cleaned += chars[k];
                }
                auto cleaned_chars = utf8_chars(cleaned);
                for (int size : {2, 3, 4}) {
                    if (static_cast<int>(cleaned_chars.size()) < size) continue;
                    for (size_t k = 0; k + static_cast<size_t>(size) <= cleaned_chars.size(); ++k) {
                        std::string token;
                        for (int t = 0; t < size; ++t) token += cleaned_chars[k + t];
                        if (!stopwords.count(token)) add(token);
                        if (static_cast<int>(out.size()) >= limit) break;
                    }
                    if (static_cast<int>(out.size()) >= limit) break;
                }
            }
            i = j;
        }
    }
    if (static_cast<int>(out.size()) > limit) out.resize(static_cast<size_t>(limit));
    return out;
}

bool looks_role_exit(const std::string& text) {
    static const std::vector<std::string> words = {
        "不用扮演", "不要扮演", "别扮演", "停止扮演", "退出角色", "不演了", "不用演了", "别演了",
        "结束角色", "解除角色", "恢复正常", "做回你自己", "做回自己", "不用角色扮演", "停止角色扮演"};
    for (const auto& w : words) {
        if (text.find(w) != std::string::npos) return true;
    }
    return false;
}

bool looks_roleplay(const std::string& text) {
    if (looks_role_exit(text)) return false;
    // Strong explicit roleplay markers always count, even inside identity questions
    // ("我们来角色扮演，你是骑士").
    static const std::vector<std::string> strong = {
        "扮演", "角色扮演", "假装", "演一下", "你来演", "你演", "你来当", "你当", "设定为", "设定成", "口吻"};
    for (const auto& w : strong) {
        if (text.find(w) != std::string::npos) return true;
    }
    // Identity questions must NOT auto-enter roleplay: "你现在是什么身份",
    // "你叫什么名字", "你是谁", "你是 AI 吗" are ordinary questions.
    static const std::vector<std::string> identity_q = {
        "你是什么身份", "你现在是什么", "你现在是谁", "你是谁", "你是什么人", "你是什么", "你是做什么",
        "你叫什么", "你是AI", "你是不是AI", "你是机器人", "你是不是机器人", "你是真人", "你是真人吗"};
    for (const auto& q : identity_q) {
        if (text.find(q) != std::string::npos) return false;
    }
    // "你是老师吗？" style questions are not roleplay assignments either.
    if (text.find("你是") != std::string::npos &&
        (text.find("吗") != std::string::npos || text.find("？") != std::string::npos || text.find("?") != std::string::npos)) {
        return false;
    }
    // Role assignment forms: "你是一位骑士", "你现在是侦探", "你叫小明", "你作为诗人".
    static const std::vector<std::string> assignment = {"你是一", "你现在是", "你叫", "你作为"};
    for (const auto& w : assignment) {
        if (text.find(w) != std::string::npos) return true;
    }
    return false;
}

std::string event_category(const std::string& topic) {
    static const std::unordered_map<std::string, std::string> m = {
        {"user_message", "conversation"}, {"assistant_message", "conversation"},
        {"thread_created", "conversation"}, {"thread_renamed", "conversation"},
        {"thread_linked", "conversation"}, {"role_set", "conversation"},
        {"role_cleared", "conversation"}, {"prompt_compiled", "conversation"},
        {"chat_completed", "conversation"}, {"ingress_received", "conversation"},
        {"dsh_prepare", "conversation"}, {"dsh_observe", "conversation"},
        {"persona_proposed", "persona"}, {"persona_updated", "persona"},
        {"persona_confirmed", "persona"}, {"persona_rejected", "persona"},
        {"persona_rollback", "persona"}, {"role_promoted", "persona"},
        {"memory_written", "memory"}, {"memory_forgotten", "memory"},
        {"memory_corrected", "memory"}, {"memory_consolidated", "memory"},
        {"world_action", "world"}, {"world_observed", "world"},
        {"phone_message_received", "world"}, {"phone_message_delivered", "world"},
        {"mind_thought", "conversation"}, {"maintenance_action", "world"},
        {"maintenance_result", "world"}, {"prop_registered", "world"},
        {"standby_loop", "world"},
        {"action_recorded", "actions"},
        {"outbox_enqueued", "outbox"}, {"outbox_delivered", "outbox"},
        {"local_worker_job", "local"}, {"feedback", "feedback"}};
    auto it = m.find(topic);
    return it == m.end() ? "system" : it->second;
}

namespace {
const std::vector<std::string>& all_known_topics() {
    static const std::vector<std::string> v = {
        "user_message", "assistant_message", "thread_created", "thread_renamed", "thread_linked",
        "role_set", "role_cleared", "prompt_compiled", "chat_completed", "ingress_received",
        "dsh_prepare", "dsh_observe", "persona_proposed", "persona_updated", "persona_confirmed",
        "persona_rejected", "persona_rollback", "role_promoted", "memory_written", "memory_forgotten",
        "memory_corrected", "memory_consolidated", "world_action", "world_observed",
        "phone_message_received", "phone_message_delivered", "action_recorded",
        "mind_thought", "maintenance_action", "maintenance_result", "prop_registered",
        "standby_loop",
        "outbox_enqueued", "outbox_delivered", "local_worker_job", "feedback"};
    return v;
}

std::vector<std::string> topics_for_category(const std::string& category) {
    if (category == "system") return {};
    std::vector<std::string> out;
    for (const auto& t : all_known_topics()) {
        if (event_category(t) == category) out.push_back(t);
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// ThreadRegistry
// ---------------------------------------------------------------------------

std::optional<json> ThreadRegistry::get(const std::string& thread_id) {
    auto row = db.one("SELECT * FROM threads WHERE id=?", json::array({thread_id}));
    if (!row) return std::nullopt;
    return row_to_json(*row);
}

json ThreadRegistry::row_to_json(const json& row) {
    json d = row;
    d["tags"] = jload(jstr(d, "tags_json", "[]"), json::array());
    d.erase("tags_json");
    int64_t ec = db.scalar_int("SELECT COUNT(*) AS n FROM events WHERE thread_id=?", json::array({d.value("id", "")}));
    d["event_count"] = ec;
    auto last = db.one("SELECT occurred_at FROM events WHERE thread_id=? ORDER BY rowid DESC LIMIT 1", json::array({d.value("id", "")}));
    d["last_event_at"] = last ? (*last).value("occurred_at", json(nullptr)) : json(nullptr);
    auto role = active_role(d.value("id", ""));
    d["active_role"] = role ? *role : json(nullptr);
    return d;
}

std::optional<json> ThreadRegistry::ensure(const std::string& thread_id, const std::string& kind,
                                           const std::string& title, const json& tags,
                                           const std::string& privacy, bool create) {
    if (!thread_id.empty()) {
        auto existing = get(thread_id);
        if (existing) return existing;
        if (!create) return std::nullopt;
    }
    if (!create) return std::nullopt;
    std::string tid = thread_id.empty() ? new_id("thr") : thread_id;
    std::string now = now_iso();
    std::string k = kind.empty() ? "conversation" : kind;
    std::string t = title.empty() ? (k == "conversation" ? "新对话" : k) : title;
    db.exec("INSERT INTO threads(id,kind,title,status,summary,tags_json,privacy,created_at,updated_at) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            json::array({tid, k, utf8_truncate(t, 120), "active", "", jdump(tags.is_array() ? tags : json::array()),
                         privacy, now, now}));
    return get(tid);
}

std::vector<json> ThreadRegistry::list(int limit) {
    if (limit <= 0) limit = 50;
    if (limit > 500) limit = 500;
    auto rows = db.query("SELECT * FROM threads ORDER BY updated_at DESC, rowid DESC LIMIT ?", json::array({limit}));
    std::vector<json> out;
    for (const auto& r : rows) out.push_back(row_to_json(r));
    return out;
}

void ThreadRegistry::touch(const std::string& thread_id, const std::optional<std::string>& summary,
                           const std::optional<std::string>& title) {
    std::string now = now_iso();
    if (summary.has_value() && title.has_value()) {
        db.exec("UPDATE threads SET updated_at=?, summary=?, title=? WHERE id=?",
                json::array({now, utf8_truncate(*summary, 500), utf8_truncate(*title, 120), thread_id}));
    } else if (summary.has_value()) {
        db.exec("UPDATE threads SET updated_at=?, summary=? WHERE id=?",
                json::array({now, utf8_truncate(*summary, 500), thread_id}));
    } else if (title.has_value()) {
        db.exec("UPDATE threads SET updated_at=?, title=? WHERE id=?", json::array({now, utf8_truncate(*title, 120), thread_id}));
    } else {
        db.exec("UPDATE threads SET updated_at=? WHERE id=?", json::array({now, thread_id}));
    }
}

json ThreadRegistry::link(const std::string& from_thread, const std::string& to_thread, const std::string& kind,
                          const json& evidence, double confidence) {
    std::string k = kind.empty() ? "related" : kind;
    db.exec("INSERT OR REPLACE INTO thread_links(from_thread,to_thread,kind,evidence_json,confidence,created_at) "
            "VALUES(?,?,?,?,?,?)",
            json::array({from_thread, to_thread, k, jdump(evidence.is_array() ? evidence : json::array()), confidence, now_iso()}));
    auto row = db.one("SELECT * FROM thread_links WHERE from_thread=? AND to_thread=? AND kind=?",
                      json::array({from_thread, to_thread, k}));
    json out = row ? *row : json::object();
    if (out.contains("evidence_json")) {
        out["evidence"] = jload(jstr(out, "evidence_json", "[]"), json::array());
        out.erase("evidence_json");
    }
    return out;
}

std::vector<json> ThreadRegistry::links(const std::string& thread_id) {
    std::vector<json> rows;
    if (!thread_id.empty()) {
        rows = db.query("SELECT * FROM thread_links WHERE from_thread=? OR to_thread=? ORDER BY created_at DESC",
                        json::array({thread_id, thread_id}));
    } else {
        rows = db.query("SELECT * FROM thread_links ORDER BY created_at DESC LIMIT 100");
    }
    std::vector<json> out;
    for (auto r : rows) {
        r["evidence"] = jload(jstr(r, "evidence_json", "[]"), json::array());
        r.erase("evidence_json");
        out.push_back(r);
    }
    return out;
}

json ThreadRegistry::set_role(const std::string& thread_id, const json& role) {
    std::string now = now_iso();
    db.exec("INSERT OR REPLACE INTO role_sessions(session_id,role_json,thread_id,active,updated_at) VALUES(?,?,?,?,?)",
            json::array({thread_id, jdump(role), thread_id, 1, now}));
    return role;
}

json ThreadRegistry::clear_role(const std::string& thread_id) {
    db.exec("UPDATE role_sessions SET active=0, updated_at=? WHERE session_id=? OR thread_id=?",
            json::array({now_iso(), thread_id, thread_id}));
    return json{{"cleared", true}, {"thread_id", thread_id}};
}

std::optional<json> ThreadRegistry::active_role(const std::string& thread_id) {
    auto row = db.one("SELECT * FROM role_sessions WHERE (session_id=? OR thread_id=?) AND active=1 ORDER BY updated_at DESC LIMIT 1",
                      json::array({thread_id, thread_id}));
    if (!row) return std::nullopt;
    json role = jload(jstr(*row, "role_json", "{}"), json::object());
    if (!role.is_object()) role = json::object();
    return role;
}

// ---------------------------------------------------------------------------
// EventLog
// ---------------------------------------------------------------------------

json EventLog::row_to_json(const json& row) {
    json d = row;
    d["seq"] = d.value("seq", static_cast<int64_t>(0));
    d["cues"] = jload(jstr(d, "cues_json", "[]"), json::array());
    d.erase("cues_json");
    d["evidence"] = jload(jstr(d, "evidence_json", "[]"), json::array());
    d.erase("evidence_json");
    d["target"] = d.contains("target_json") ? jload(jstr(d, "target_json", ""), json(nullptr)) : json(nullptr);
    if (d.contains("target_json")) {
        if (d["target_json"].is_null()) d["target"] = nullptr;
        d.erase("target_json");
    }
    d["payload"] = jload(jstr(d, "payload_json", "{}"), json::object());
    d.erase("payload_json");
    d["roleplay"] = jbool(d, "roleplay", false);
    if (d.contains("deadline_ms")) d.erase("deadline_ms");
    return d;
}

json EventLog::append(const EventInput& in) {
    if (!in.idempotency_key.empty()) {
        auto existing = get_by_idempotency(in.idempotency_key);
        if (existing) return *existing;
    }
    std::string eid = new_id("evt");
    std::string now = now_iso();
    std::string occurred = in.occurred_at.empty() ? now : in.occurred_at;
    std::string known = in.known_at.empty() ? now : in.known_at;
    json target = in.target.has_value() ? *in.target : json(nullptr);
    db.exec("INSERT INTO events(id,topic,producer,occurred_at,known_at,thread_id,parent_event_id,"
            "correlation_id,causal_id,cues_json,roleplay,priority,evidence_json,confidence,"
            "idempotency_key,failure_policy,target_json,payload_json,status) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            json::array({eid, in.topic, in.producer, occurred, known,
                         in.thread_id.empty() ? json(nullptr) : json(in.thread_id),
                         in.parent_event_id.empty() ? json(nullptr) : json(in.parent_event_id),
                         in.correlation_id.empty() ? (in.thread_id.empty() ? json(nullptr) : json(in.thread_id)) : json(in.correlation_id),
                         in.causal_id.empty() ? (in.parent_event_id.empty() ? json(nullptr) : json(in.parent_event_id)) : json(in.causal_id),
                         jdump(json(in.cues)), in.roleplay ? 1 : 0, in.priority, jdump(json(in.evidence)),
                         in.confidence, in.idempotency_key.empty() ? json(nullptr) : json(in.idempotency_key),
                         in.failure_policy, target.is_null() ? json(nullptr) : json(jdump(target)),
                         jdump(in.payload.is_object() ? in.payload : json::object()), in.status}));
    auto got = get(eid);
    return got ? *got : json::object();
}

std::optional<json> EventLog::get(const std::string& id) {
    auto row = db.one("SELECT rowid AS seq, * FROM events WHERE id=?", json::array({id}));
    if (!row) return std::nullopt;
    return row_to_json(*row);
}

std::optional<json> EventLog::get_by_idempotency(const std::string& key) {
    if (key.empty()) return std::nullopt;
    auto row = db.one("SELECT rowid AS seq, * FROM events WHERE idempotency_key=?", json::array({key}));
    if (!row) return std::nullopt;
    return row_to_json(*row);
}

namespace {
struct WhereClause {
    std::string sql;
    json params = json::array();
};

WhereClause build_where(const EventFilter& f) {
    WhereClause w;
    w.sql = " WHERE 1=1";
    if (!f.thread_id.empty()) {
        w.sql += " AND thread_id=?";
        w.params.push_back(f.thread_id);
    }
    if (!f.topic.empty()) {
        if (ends_with(f.topic, "*")) {
            w.sql += " AND topic LIKE ?";
            w.params.push_back(f.topic.substr(0, f.topic.size() - 1) + "%");
        } else {
            w.sql += " AND topic=?";
            w.params.push_back(f.topic);
        }
    }
    if (!f.category.empty()) {
        if (f.category == "system") {
            std::string in;
            for (const auto& t : all_known_topics()) {
                if (!in.empty()) in += ",";
                in += "?";
                w.params.push_back(t);
            }
            w.sql += " AND topic NOT IN (" + in + ")";
        } else {
            auto topics = topics_for_category(f.category);
            if (topics.empty()) {
                w.sql += " AND 1=0";
            } else {
                std::string in;
                for (const auto& t : topics) {
                    if (!in.empty()) in += ",";
                    in += "?";
                    w.params.push_back(t);
                }
                w.sql += " AND topic IN (" + in + ")";
            }
        }
    }
    if (!f.q.empty()) {
        w.sql += " AND (instr(lower(topic), lower(?)) > 0 OR instr(lower(payload_json), lower(?)) > 0)";
        w.params.push_back(f.q);
        w.params.push_back(f.q);
    }
    if (f.before_seq.has_value()) {
        w.sql += " AND rowid < ?";
        w.params.push_back(*f.before_seq);
    }
    return w;
}
}  // namespace

std::vector<json> EventLog::list(const EventFilter& f) {
    auto w = build_where(f);
    int limit = f.limit;
    if (limit <= 0) limit = 100;
    if (limit > 500) limit = 500;
    w.params.push_back(limit);
    auto rows = db.query("SELECT rowid AS seq, * FROM events" + w.sql + " ORDER BY rowid DESC LIMIT ?", w.params);
    std::vector<json> out;
    for (const auto& r : rows) out.push_back(row_to_json(r));
    return out;
}

int64_t EventLog::count(const EventFilter& f) {
    auto w = build_where(f);
    return db.scalar_int("SELECT COUNT(*) AS n FROM events" + w.sql, w.params);
}

std::vector<json> EventLog::thread_events(const std::string& thread_id, int limit) {
    if (limit <= 0) limit = 100;
    if (limit > 1000) limit = 1000;
    auto rows = db.query("SELECT rowid AS seq, * FROM events WHERE thread_id=? ORDER BY rowid DESC LIMIT ?",
                         json::array({thread_id, limit}));
    std::reverse(rows.begin(), rows.end());
    std::vector<json> out;
    for (const auto& r : rows) out.push_back(row_to_json(r));
    return out;
}

void EventLog::update(const std::string& id, const std::optional<std::string>& status, const json* payload) {
    if (status.has_value()) {
        db.exec("UPDATE events SET status=? WHERE id=?", json::array({*status, id}));
    }
    if (payload != nullptr) {
        auto row = db.one("SELECT payload_json FROM events WHERE id=?", json::array({id}));
        json merged = row ? jload(jstr(*row, "payload_json", "{}"), json::object()) : json::object();
        if (!merged.is_object()) merged = json::object();
        for (auto& [k, v] : payload->items()) merged[k] = v;
        db.exec("UPDATE events SET payload_json=? WHERE id=?", json::array({jdump(merged), id}));
    }
}

json EventLog::cues(const std::string& thread_id, const std::string& q, int limit) {
    if (limit <= 0) limit = 50;
    if (limit > 500) limit = 500;
    std::string sql = "SELECT id,thread_id,cues_json,occurred_at FROM events WHERE cues_json != '[]'";
    json params = json::array();
    if (!thread_id.empty()) {
        sql += " AND thread_id=?";
        params.push_back(thread_id);
    }
    sql += " ORDER BY rowid DESC LIMIT 5000";
    auto rows = db.query(sql, params);
    struct Agg {
        std::string cue;
        int64_t count = 0;
        std::vector<std::string> threads;
        std::vector<std::string> event_ids;
        std::string last_at;
    };
    std::map<std::string, Agg> agg;
    for (const auto& r : rows) {
        json cs = jload(jstr(r, "cues_json", "[]"), json::array());
        if (!cs.is_array()) continue;
        std::string tid = jstr(r, "thread_id", "");
        std::string at = jstr(r, "occurred_at", "");
        std::string eid = jstr(r, "id", "");
        for (const auto& c : cs) {
            if (!c.is_string()) continue;
            std::string cue = c.get<std::string>();
            if (cue.empty()) continue;
            if (!q.empty() && !contains_ci(cue, q)) continue;
            auto& a = agg[cue];
            a.cue = cue;
            a.count++;
            if (!tid.empty() && std::find(a.threads.begin(), a.threads.end(), tid) == a.threads.end()) a.threads.push_back(tid);
            if (a.event_ids.size() < 8) a.event_ids.push_back(eid);
            if (a.last_at.empty() || at > a.last_at) a.last_at = at;
        }
    }
    std::vector<Agg> items;
    for (auto& [k, v] : agg) items.push_back(v);
    std::sort(items.begin(), items.end(), [](const Agg& a, const Agg& b) {
        if (a.count != b.count) return a.count > b.count;
        if (a.last_at != b.last_at) return a.last_at > b.last_at;
        return a.cue < b.cue;
    });
    json out = json::array();
    for (const auto& a : items) {
        if (static_cast<int>(out.size()) >= limit) break;
        out.push_back({{"cue", a.cue}, {"count", a.count}, {"threads", a.threads}, {"last_at", a.last_at}, {"event_ids", a.event_ids}});
    }
    return out;
}

}  // namespace galaxy
