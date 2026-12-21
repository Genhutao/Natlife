#include "hub.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <sstream>

namespace galaxy {

namespace {

// Direct conversation channels: the user is talking to the AI directly (Web UI,
// DSH, OpenAI-compatible clients, CLI, generic adapter). Everything else is an
// external messaging platform whose messages land on the phone inbox first.
bool direct_platform(const std::string& platform) {
    static const std::set<std::string> direct = {
        "web", "webui", "dsh", "openai", "cli", "generic", "api", "test", "system",
        "internal", "local", "debug", "mock", "playground"};
    return direct.count(platform) > 0;
}

std::string phone_object_location_locked(Database& db) {
    auto row = db.one("SELECT location FROM world_objects WHERE id='phone'");
    return row ? jstr(*row, "location", "") : "";
}

json phone_state_locked(Database& db) {
    auto row = db.one("SELECT state_json FROM world_objects WHERE id='phone'");
    if (!row) return json::object();
    json st = jload(jstr(*row, "state_json", "{}"), json::object());
    if (!st.is_object()) st = json::object();
    return st;
}

int pending_count_locked(Database& db) {
    return static_cast<int>(db.scalar_int("SELECT COUNT(*) AS n FROM phone_messages WHERE status='pending'"));
}

int unanswered_count_locked(Database& db) {
    return static_cast<int>(db.scalar_int("SELECT COUNT(*) AS n FROM phone_messages WHERE status='delivered'"));
}

void set_phone_state_locked(Database& db, const json& state, const std::string& now) {
    db.exec("UPDATE world_objects SET state_json=?, version=version+1, updated_at=? WHERE id='phone'",
            json::array({jdump(state), now}));
}

json row_to_message(const json& row) {
    json m = row;
    m["meta"] = jload(jstr(m, "meta_json", "{}"), json::object());
    m.erase("meta_json");
    if (m.contains("external_message_id") && m["external_message_id"].is_null()) m.erase("external_message_id");
    return m;
}

std::string message_display(const json& m) {
    std::string platform = jstr(m, "platform", "?");
    std::string sender = jstr(m, "sender", "");
    std::string kind = jstr(m, "kind", "message");
    std::string content = utf8_truncate(jstr(m, "content", ""), 120);
    std::string prefix = "[" + platform;
    if (!sender.empty()) prefix += " " + sender;
    if (kind == "notification") prefix += " 通知";
    prefix += "] ";
    return prefix + content;
}

std::string message_user_text(const json& m) {
    return message_display(m);
}

}  // namespace

bool is_phone_gated_platform(const std::string& raw_platform) {
    std::string p = to_lower_ascii(trim(raw_platform));
    if (p.empty()) return false;
    return !direct_platform(p);
}

// ---------------------------------------------------------------------------
// phone inbox helpers (PersonHub)
// ---------------------------------------------------------------------------

bool PersonHub::phone_held_locked() {
    return phone_object_location_locked(db_) == "held";
}

json PersonHub::phone_summary_locked(const std::string& thread_id, const std::string& status, int limit, bool ai_view) {
    if (limit <= 0) limit = 50;
    if (limit > 200) limit = 200;
    json phone = world_.get_object("phone").value_or(json(nullptr));
    std::string loc = phone.is_object() ? jstr(phone, "location", "") : "";
    json state = phone.is_object() ? phone.value("state", json::object()) : json::object();
    if (!state.is_object()) state = json::object();
    std::string sql = "SELECT * FROM phone_messages WHERE 1=1";
    json params = json::array();
    if (!thread_id.empty()) {
        sql += " AND thread_id=?";
        params.push_back(thread_id);
    }
    if (!status.empty()) {
        sql += " AND status=?";
        params.push_back(status);
    }
    sql += " ORDER BY rowid DESC LIMIT ?";
    params.push_back(limit);
    json messages = json::array();
    for (const auto& r : db_.query(sql, params)) messages.push_back(row_to_message(r));
    int pending = pending_count_locked(db_);
    int unanswered = unanswered_count_locked(db_);
    bool held = loc == "held";
    // AI-facing view: while the phone is not in hand, hide message content, unread
    // counts, pending/unanswered counts and even whether any message exists. This is
    // the view used by DSH's galaxy_phone_inbox / galaxy_world_look tools; the human
    // panel (observer view) still sees the full inbox for oversight.
    if (ai_view && !held) {
        return json{
            {"view", "ai"},
            {"location", loc},
            {"held", false},
            {"state", {{"screen", "off"}, {"unread", 0}}},
            {"unread", 0},
            {"pending", nullptr},
            {"unanswered", nullptr},
            {"messages", json::array()},
            {"total", nullptr},
            {"note", "手机不在手上（未拿手机）：外部消息只在手机上排队，内容/数量对 AI 不可见；先 take phone（或 take phone 后 phone_look）才能查看。人类观察视图（/api/phone 默认）仍可查看收件箱。"},
        };
    }
    json out = {
        {"view", ai_view ? "ai" : "observer"},
        {"location", loc},
        {"held", held},
        {"state", state},
        {"unread", pending},
        {"pending", pending},
        {"unanswered", unanswered},
        {"messages", messages},
        {"total", static_cast<int>(db_.scalar_int("SELECT COUNT(*) AS n FROM phone_messages"))},
        {"note", "外部平台（QQ/Bilibili/微信/Telegram/Discord/Slack/短信/群聊等）的消息先落在手机上；只有 AI 拿到手机（take phone / phone_look）后才会看到内容并触发回复。phone_look/phone_reply 需要手机在手。"},
    };
    return out;
}

json PersonHub::phone_inbox(const std::string& thread_id, const std::string& status, int limit, bool ai_view) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    json s = phone_summary_locked(thread_id, status, limit, ai_view);
    s["ok"] = true;
    return s;
}

json PersonHub::phone_prompt_locked(const std::string& thread_id) {
    (void)thread_id;
    json summary = phone_summary_locked("", "", 12);
    bool held = jbool(summary, "held", false);
    json out = {
        {"held", held},
        {"location", summary.value("location", "")},
        {"note", summary.value("note", "")},
    };
    if (!held) {
        // Do not leak message content, unread count, or even whether messages exist
        // while the phone is not in hand.
        out["state"] = {{"screen", "off"}, {"unread", 0}};
        out["pending"] = nullptr;
        out["unanswered"] = nullptr;
        out["messages"] = json::array();
        out["gating_note"] = "手机不在手上：外部消息只在拿到手机后才可见；没拿手机时不要声称看到/回复了外部消息。";
        return out;
    }
    json msgs = json::array();
    for (const auto& m : summary.value("messages", json::array())) {
        std::string st = jstr(m, "status", "");
        if (st == "pending" || st == "delivered" || st == "replied") msgs.push_back(m);
        if (msgs.size() >= 8) break;
    }
    out["state"] = summary.value("state", json::object());
    out["pending"] = summary.value("pending", 0);
    out["unanswered"] = summary.value("unanswered", 0);
    out["messages"] = msgs;
    out["gating_note"] = "手机在手上：以下外部消息已送达；回复请用 phone_reply（params.content + 可选 message_id）或 outbox，不要只靠 speech 假装已发送。";
    return out;
}

json PersonHub::phone_enqueue_locked(const std::string& platform, const std::string& channel,
                                     const std::string& sender, const std::string& user_id,
                                     const std::string& raw_content, const std::string& kind,
                                     const std::string& external_message_id, const std::string& thread_id,
                                     const json& meta) {
    std::string content = trim(raw_content);
    if (content.empty()) throw std::invalid_argument("phone message content is required");
    std::string now = now_iso();
    std::string mid = new_id("pmsg");
    std::string k = kind.empty() ? "message" : kind;
    if (k != "message" && k != "notification") k = "message";
    db_.exec("INSERT INTO phone_messages(id,thread_id,platform,channel,sender,user_id,content,kind,status,"
             "external_message_id,received_at,meta_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
             json::array({mid, thread_id.empty() ? json(nullptr) : json(thread_id), platform,
                          channel.empty() ? json(nullptr) : json(channel),
                          sender.empty() ? json(nullptr) : json(sender),
                          user_id.empty() ? json(nullptr) : json(user_id),
                          utf8_truncate(content, 4000), k, "pending",
                          external_message_id.empty() ? json(nullptr) : json(external_message_id), now,
                          jdump(meta.is_object() ? meta : json::object())}));
    // Phone state: unread = pending; screen stays as-is unless the phone is held.
    json st = phone_state_locked(db_);
    st["unread"] = pending_count_locked(db_);
    if (phone_held_locked() && !st.contains("screen")) st["screen"] = "on";
    set_phone_state_locked(db_, st, now);
    auto row = db_.one("SELECT * FROM phone_messages WHERE id=?", json::array({mid}));
    json msg = row ? row_to_message(*row) : json::object();
    EventInput ev;
    ev.topic = "phone_message_received";
    ev.producer = "phone";
    ev.thread_id = thread_id;
    ev.cues = extract_cues(content);
    ev.payload = {{"message_id", mid}, {"platform", platform}, {"channel", channel}, {"sender", sender},
                  {"user_id", user_id}, {"content", utf8_truncate(content, 1000)}, {"kind", k},
                  {"status", "pending"}, {"external_message_id", external_message_id},
                  {"thread_id", thread_id}, {"external", true}, {"gated", "phone"},
                  {"phone_location", phone_object_location_locked(db_)}};
    json e = events_.append(ev);
    msg["event_id"] = e["id"];
    return msg;
}

json PersonHub::phone_deliver_pending_locked(const std::string& trigger, const std::string& skip_message_id) {
    std::string now = now_iso();
    auto rows = db_.query("SELECT * FROM phone_messages WHERE status='pending' ORDER BY rowid ASC", json::array());
    json delivered = json::array();
    std::vector<std::string> event_ids;
    for (const auto& raw : rows) {
        std::string mid = jstr(raw, "id", "");
        if (!skip_message_id.empty() && mid == skip_message_id) continue;
        json msg = row_to_message(raw);
        std::string tid = jstr(msg, "thread_id", "");
        if (!tid.empty()) {
            if (!threads_.get(tid)) {
                std::string platform = jstr(msg, "platform", "phone");
                std::string sender = jstr(msg, "sender", jstr(msg, "user_id", ""));
                auto th = ensure_thread_locked(tid, "platform", platform + "/" + (sender.empty() ? "default" : sender));
                EventInput te;
                te.topic = "thread_created";
                te.producer = "hub";
                te.thread_id = tid;
                te.payload = {{"thread_id", tid}, {"title", th.value("title", "")}, {"kind", "platform"},
                              {"platform", platform}, {"source", "phone"}};
                event_ids.push_back(events_.append(te)["id"]);
            }
        }
        db_.exec("UPDATE phone_messages SET status='delivered', delivered_at=? WHERE id=?", json::array({now, mid}));
        auto updated_row = db_.one("SELECT * FROM phone_messages WHERE id=?", json::array({mid}));
        json updated = updated_row ? row_to_message(*updated_row) : msg;
        std::string formatted = message_user_text(updated);
        EventInput de;
        de.topic = "phone_message_delivered";
        de.producer = "phone";
        de.thread_id = tid;
        de.cues = extract_cues(formatted);
        de.payload = {{"message_id", mid}, {"platform", jstr(updated, "platform", "")},
                      {"sender", jstr(updated, "sender", "")}, {"content", utf8_truncate(jstr(updated, "content", ""), 1000)},
                      {"kind", jstr(updated, "kind", "message")}, {"thread_id", tid},
                      {"trigger", trigger}, {"status", "delivered"}, {"external", true}};
        json dev = events_.append(de);
        event_ids.push_back(dev["id"]);
        std::string user_ev_id;
        if (!tid.empty()) {
            EventInput ue;
            ue.topic = "user_message";
            ue.producer = "phone";
            ue.thread_id = tid;
            ue.cues = extract_cues(formatted);
            ue.payload = {{"text", formatted}, {"source", "phone"}, {"platform", jstr(updated, "platform", "")},
                          {"sender", jstr(updated, "sender", "")}, {"phone_message_id", mid},
                          {"external", true}, {"message_kind", jstr(updated, "kind", "message")}};
            json uev = events_.append(ue);
            user_ev_id = uev["id"];
            event_ids.push_back(user_ev_id);
            threads_.touch(tid, utf8_truncate(formatted, 300));
        }
        updated["user_event_id"] = user_ev_id.empty() ? json(nullptr) : json(user_ev_id);
        updated["delivered_event_id"] = dev["id"];
        delivered.push_back(updated);
    }
    json st = phone_state_locked(db_);
    st["unread"] = pending_count_locked(db_);
    set_phone_state_locked(db_, st, now);
    json out = {{"delivered", delivered}, {"count", static_cast<int>(delivered.size())},
                {"event_ids", event_ids}, {"trigger", trigger}};
    return out;
}

json PersonHub::phone_reply_locked(const std::string& raw_content, const std::string& message_id,
                                   const std::string& channel_override, const std::string& to_override,
                                   const std::string& thread_id) {
    std::string content = trim(raw_content);
    if (content.empty()) throw std::invalid_argument("phone_reply requires content");
    std::string now = now_iso();
    json msg = nullptr;
    if (!message_id.empty()) {
        auto r = db_.one("SELECT * FROM phone_messages WHERE id=?", json::array({message_id}));
        if (!r) throw std::invalid_argument("phone message not found: " + message_id);
        msg = row_to_message(*r);
    } else {
        auto r = db_.one("SELECT * FROM phone_messages WHERE status='delivered' ORDER BY rowid DESC LIMIT 1");
        if (!r) r = db_.one("SELECT * FROM phone_messages WHERE status='replied' ORDER BY rowid DESC LIMIT 1");
        if (r) msg = row_to_message(*r);
    }
    std::string mid;
    if (msg.is_object()) {
        mid = jstr(msg, "id", "");
        // Replying implies the phone is in hand; a pending message becomes delivered.
        if (jstr(msg, "status", "") == "pending") {
            db_.exec("UPDATE phone_messages SET status='delivered', delivered_at=? WHERE id=?", json::array({now, mid}));
            EventInput de;
            de.topic = "phone_message_delivered";
            de.producer = "phone";
            de.thread_id = jstr(msg, "thread_id", "");
            de.payload = {{"message_id", mid}, {"platform", jstr(msg, "platform", "")},
                          {"sender", jstr(msg, "sender", "")}, {"content", utf8_truncate(jstr(msg, "content", ""), 1000)},
                          {"kind", jstr(msg, "kind", "message")}, {"trigger", "phone_reply"},
                          {"status", "delivered"}, {"external", true}};
            events_.append(de);
        }
    }
    std::string ch = trim(channel_override);
    if (ch.empty()) ch = msg.is_object() ? jstr(msg, "platform", "phone") : "phone";
    std::string to = trim(to_override);
    if (to.empty()) {
        if (msg.is_object()) to = jstr(msg, "user_id", jstr(msg, "sender", ""));
        if (to.empty()) to = "user";
    }
    std::string tid = msg.is_object() ? jstr(msg, "thread_id", "") : "";
    if (tid.empty()) tid = thread_id;
    json target = {{"channel", ch}, {"to", to}};
    if (msg.is_object()) target["platform"] = jstr(msg, "platform", ch);
    json item = outbox_.enqueue(target, content, "reply", tid, "", {"phone:" + mid});
    EventInput oe;
    oe.topic = "outbox_enqueued";
    oe.producer = "phone";
    oe.thread_id = tid;
    oe.payload = {{"outbox_id", item["id"]}, {"target", item["target"]}, {"content", item["content"]},
                  {"kind", "reply"}, {"status", "pending"}, {"origin", "phone_reply"},
                  {"phone_message_id", mid}};
    json oev = events_.append(oe);
    if (!mid.empty()) {
        db_.exec("UPDATE phone_messages SET status='replied', replied_at=?, reply_outbox_id=? WHERE id=?",
                 json::array({now, item["id"], mid}));
        auto r = db_.one("SELECT * FROM phone_messages WHERE id=?", json::array({mid}));
        if (r) msg = row_to_message(*r);
    }
    json st = phone_state_locked(db_);
    st["last_reply"] = content;
    st["screen"] = "chat";
    st["unread"] = pending_count_locked(db_);
    set_phone_state_locked(db_, st, now);
    std::string platform = msg.is_object() ? jstr(msg, "platform", ch) : ch;
    std::string sender = msg.is_object() ? jstr(msg, "sender", "") : "";
    std::string observation = "在手机上回复";
    if (!platform.empty()) observation += " " + platform;
    if (!sender.empty()) observation += " " + sender;
    observation += "：" + utf8_truncate(content, 60);
    json effects = {{"reply_queued", true}, {"content", content}, {"outbox_id", item["id"]},
                    {"channel", ch}, {"to", to}, {"platform", platform}};
    if (!mid.empty()) effects["message_id"] = mid;
    return json{{"ok", true}, {"status", "executed"}, {"intent", "phone_reply"}, {"target", "phone"},
                {"effects", effects}, {"observation", observation}, {"outbox", item},
                {"outbox_event_id", oev["id"]}, {"message", msg.is_object() ? msg : json(nullptr)}};
}

json PersonHub::execute_action_locked(const std::string& raw_intent, const std::string& raw_target,
                                      const json& params, const std::string& thread_id, const std::string& actor,
                                      bool roleplay) {
    std::string intent = to_lower_ascii(trim(raw_intent));
    std::string target = trim(raw_target);
    if (roleplay) return world_.execute(intent, target, params, thread_id, actor, true);
    std::string now = now_iso();
    // take phone: acquiring the phone reveals/delivers pending external messages.
    if ((intent == "take" || intent == "pick") && target == "phone") {
        json res = world_.execute(intent, target, params, thread_id, actor, false);
        if (!jbool(res, "ok", false)) return res;
        json del = phone_deliver_pending_locked("take_phone");
        int n = del.value("count", 0);
        json st = phone_state_locked(db_);
        st["screen"] = "on";
        st["unread"] = pending_count_locked(db_);
        set_phone_state_locked(db_, st, now);
        json effects = res.value("effects", json::object());
        effects["location"] = "held";
        effects["screen"] = "on";
        effects["delivered"] = n;
        effects["message_ids"] = [&]() {
            json ids = json::array();
            for (const auto& m : del.value("delivered", json::array())) ids.push_back(m.value("id", ""));
            return ids;
        }();
        effects["unread"] = pending_count_locked(db_);
        res["effects"] = effects;
        res["observation"] = n > 0 ? ("拿到了手机，屏幕亮起：有 " + std::to_string(n) + " 条新消息") : "拿到了手机，屏幕亮着，没有新消息";
        res["delivered"] = del.value("delivered", json::array());
        res["delivered_event_ids"] = del.value("event_ids", json::array());
        return res;
    }
    if (intent == "phone_look") {
        auto ph = db_.one("SELECT location, state_json FROM world_objects WHERE id='phone'");
        if (!ph) return json{{"ok", false}, {"status", "failed"}, {"intent", "phone_look"}, {"target", "phone"},
                             {"error", "phone not found"}, {"effects", json::object()}};
        if (jstr(*ph, "location", "") != "held") {
            return json{{"ok", false}, {"status", "failed"}, {"intent", "phone_look"}, {"target", "phone"},
                        {"error", "phone is not held; take the phone first"}, {"effects", json::object()}};
        }
        json res = world_.execute("phone_look", "phone", params, thread_id, actor, false);
        json del = phone_deliver_pending_locked("phone_look");
        int n = del.value("count", 0);
        json st = phone_state_locked(db_);
        st["screen"] = "on";
        st["unread"] = pending_count_locked(db_);
        set_phone_state_locked(db_, st, now);
        // Show newly delivered + still-unanswered messages so the observation (and
        // the next self-state readback) carries the actual content.
        json recent = json::array();
        for (const auto& r : db_.query("SELECT * FROM phone_messages WHERE status IN ('delivered','pending') ORDER BY rowid DESC LIMIT 5", json::array())) {
            recent.push_back(row_to_message(r));
        }
        std::reverse(recent.begin(), recent.end());
        std::string observation;
        if (n > 0) {
            observation = "手机屏幕亮起：";
            bool first = true;
            for (const auto& m : del.value("delivered", json::array())) {
                if (!first) observation += "；";
                first = false;
                observation += message_display(m);
            }
        } else if (!recent.empty()) {
            observation = "手机上没有新消息；还有待回复：";
            bool first = true;
            for (const auto& m : recent) {
                if (!first) observation += "；";
                first = false;
                observation += message_display(m);
            }
        } else {
            observation = "手机屏幕亮了，没有新消息";
        }
        json effects = res.value("effects", json::object());
        effects["unread"] = pending_count_locked(db_);
        effects["delivered"] = n;
        effects["message_ids"] = [&]() {
            json ids = json::array();
            for (const auto& m : del.value("delivered", json::array())) ids.push_back(m.value("id", ""));
            return ids;
        }();
        effects["unanswered"] = unanswered_count_locked(db_);
        effects["screen"] = "on";
        res["effects"] = effects;
        res["observation"] = observation;
        res["delivered"] = del.value("delivered", json::array());
        res["delivered_event_ids"] = del.value("event_ids", json::array());
        res["messages"] = recent;
        return res;
    }
    if (intent == "phone_reply") {
        auto ph = db_.one("SELECT location FROM world_objects WHERE id='phone'");
        if (!ph) return json{{"ok", false}, {"status", "failed"}, {"intent", "phone_reply"}, {"target", "phone"},
                             {"error", "phone not found"}, {"effects", json::object()}};
        std::string content = trim(jstr(params, "content", jstr(params, "text", "")));
        if (content.empty()) {
            return json{{"ok", false}, {"status", "failed"}, {"intent", "phone_reply"}, {"target", "phone"},
                        {"error", "phone_reply requires content"}, {"effects", json::object()}};
        }
        if (jstr(*ph, "location", "") != "held") {
            return json{{"ok", false}, {"status", "failed"}, {"intent", "phone_reply"}, {"target", "phone"},
                        {"error", "phone is not held; take the phone first"}, {"effects", json::object()}};
        }
        return phone_reply_locked(content, jstr(params, "message_id", ""), jstr(params, "channel", ""),
                                  jstr(params, "to", ""), thread_id);
    }
    // put/move the phone away: it leaves the AI's hand; external messages queue again.
    if ((intent == "put" || intent == "place" || intent == "move") && target == "phone") {
        json res = world_.execute(intent, target, params, thread_id, actor, false);
        if (!jbool(res, "ok", false)) return res;
        std::string loc = phone_object_location_locked(db_);
        if (loc != "held") {
            json st = phone_state_locked(db_);
            st["screen"] = "home";
            st["unread"] = pending_count_locked(db_);
            set_phone_state_locked(db_, st, now);
            json effects = res.value("effects", json::object());
            effects["screen"] = "home";
            effects["unread"] = pending_count_locked(db_);
            res["effects"] = effects;
            if (loc == "desk") res["observation"] = "把手机放回了书桌，屏幕熄了";
        }
        return res;
    }
    return world_.execute(intent, target, params, thread_id, actor, false);
}

}  // namespace galaxy
