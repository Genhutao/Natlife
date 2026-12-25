#include "hub.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

namespace galaxy {

namespace {

std::string event_epistemic(const json& e) {
    std::string topic = jstr(e, "topic", "");
    json p = e.value("payload", json::object());
    bool roleplay = jbool(e, "roleplay", false);
    if (topic == "world_action") {
        if (roleplay || jbool(p, "simulated", false)) return "roleplay";
        if (jstr(p, "status", "") == "failed") return "failed";
        return "executed";
    }
    if (topic == "mind_thought") return roleplay ? "roleplay" : "expressed";
    if (topic == "maintenance_result") {
        if (roleplay) return "roleplay";
        if (jbool(p, "blocked", false)) return "pending";
        if (jbool(p, "unhandled", false)) return "record";
        return "executed";
    }
    if (topic == "prop_registered") return roleplay ? "roleplay" : "observed";
    if (topic == "standby_loop") return roleplay ? "roleplay" : "executed";
    if (topic == "maintenance_action") {
        if (roleplay) return "roleplay";
        return jbool(p, "ok", true) ? "executed" : "failed";
    }
    if (topic == "action_recorded") {
        std::string st = jstr(p, "status", "executed");
        if (st == "failed" || st == "rejected") return "failed";
        if (st == "pending" || st == "proposed") return "pending";
        return "executed";
    }
    if (topic == "outbox_delivered") return jstr(p, "status", "") == "sent" ? "executed" : "failed";
    if (topic == "outbox_enqueued") return "pending";
    if (topic == "world_observed") return "observed";
    if (topic == "phone_message_received" || topic == "phone_message_delivered") return "observed";
    if (topic == "memory_written" || topic == "memory_consolidated") {
        if (roleplay) return "roleplay";
        std::string src = jstr(p, "source", "user_said");
        if (src == "consolidation" || src == "inferred") return "inferred";
        return "user_said";
    }
    if (topic == "persona_proposed") return "pending";
    if (topic == "persona_updated") {
        std::string mode = jstr(p, "mode", "");
        if (mode == "reflection" || mode == "relationship" || mode == "feedback" || mode == "long_term_role") return "inferred";
        return "user_said";
    }
    if (topic == "persona_confirmed" || topic == "persona_rejected" || topic == "persona_rollback" || topic == "role_promoted")
        return "user_said";
    if (topic == "feedback" || topic == "user_message" || topic == "ingress_received" || topic == "dsh_prepare")
        return "user_said";
    if (topic == "assistant_message") return roleplay ? "roleplay" : "expressed";
    if (topic == "local_worker_job") return "inferred";
    return "record";
}

std::string event_summary(const json& e) {
    std::string topic = jstr(e, "topic", "");
    json p = e.value("payload", json::object());
    if (topic == "user_message") return "用户：" + utf8_truncate(jstr(p, "text", ""), 90);
    if (topic == "assistant_message") return "回应：" + utf8_truncate(jstr(p, "text", ""), 90);
    if (topic == "world_action") {
        std::string s = "世界动作 " + jstr(p, "intent", "") + ":" + jstr(p, "target", "") + " → " + jstr(p, "status", "");
        if (!jstr(p, "observation", "").empty()) s += "（" + utf8_truncate(jstr(p, "observation", ""), 60) + "）";
        if (!jstr(p, "error", "").empty()) s += "（" + utf8_truncate(jstr(p, "error", ""), 60) + "）";
        return s;
    }
    if (topic == "world_observed") {
        // world_act/chat/maintenance emit `observation`; ext_world emits `text`.
        return "感知：" + utf8_truncate(jstr(p, "observation", jstr(p, "text", "")), 90);
    }
    if (topic == "mind_thought") {
        std::string s = "想：" + utf8_truncate(jstr(p, "thought", ""), 80) + "；做：" + utf8_truncate(jstr(p, "doing", ""), 40);
        return s;
    }
    if (topic == "maintenance_result") {
        std::string s = jbool(p, "blocked", false) ? "维护层拦截：" : (jbool(p, "unhandled", false) ? "维护层未匹配：" : "维护层：");
        s += utf8_truncate(jstr(p, "world_update", jstr(p, "scene_description", "")), 110);
        auto miss = p.value("missing", json::array());
        if (miss.is_array() && !miss.empty()) {
            std::vector<std::string> ms;
            for (const auto& m : miss) if (m.is_string()) ms.push_back(m.get<std::string>());
            if (!ms.empty()) s += "（缺：" + join(ms, "、") + "）";
        }
        return s;
    }
    if (topic == "maintenance_action") {
        return "维护动作 " + jstr(p, "tool", "") + ":" + jstr(p, "target", "") + " → " + jstr(p, "status", "") +
               (jstr(p, "observation", "").empty() ? "" : "（" + utf8_truncate(jstr(p, "observation", ""), 60) + "）");
    }
    if (topic == "prop_registered") {
        std::vector<std::string> names;
        for (const auto& x : p.value("props", json::array())) {
            if (x.is_object()) names.push_back(jstr(x, "name", jstr(x, "id", "")));
        }
        return "注册场景道具（" + jstr(p, "scene", "") + "）：" + utf8_truncate(join(names, "、"), 100);
    }
    if (topic == "standby_loop") {
        std::string s = jbool(p, "woke_early", false) ? "待机唤醒：" : "待机到早上：";
        s += utf8_truncate(jstr(p, "world_update", ""), 130);
        return s;
    }
    if (topic == "phone_message_received") {
        return "手机消息待查看：" + jstr(p, "platform", "") + (jstr(p, "sender", "").empty() ? "" : " " + jstr(p, "sender", "")) +
               "：" + utf8_truncate(jstr(p, "content", ""), 70);
    }
    if (topic == "phone_message_delivered") {
        return "手机消息送达：" + jstr(p, "platform", "") + (jstr(p, "sender", "").empty() ? "" : " " + jstr(p, "sender", "")) +
               "：" + utf8_truncate(jstr(p, "content", ""), 70);
    }
    if (topic == "memory_written" || topic == "memory_consolidated") return "记忆：" + utf8_truncate(jstr(p, "gist", ""), 90);
    if (topic == "memory_forgotten") return "遗忘：" + jstr(p, "memory_id", "");
    if (topic == "memory_corrected") return "更正：" + utf8_truncate(jstr(p, "new_gist", ""), 80);
    if (topic == "outbox_enqueued") return "发件箱入队：" + jstr(p.value("target", json::object()), "channel", "") + " → " + utf8_truncate(jstr(p, "content", ""), 60);
    if (topic == "outbox_delivered") return "发件箱投递：" + jstr(p, "status", "");
    if (topic == "persona_proposed") return "人格提案：" + jstr(p, "group", "") + "." + jstr(p, "field", "") + " 待确认";
    if (topic == "persona_updated") return "人格更新：" + jstr(p, "group", "") + "." + jstr(p, "field", "") + " → " + jstr(p, "new", "");
    if (topic == "persona_confirmed") return "人格确认：" + jstr(p, "group", "") + "." + jstr(p, "field", "");
    if (topic == "persona_rejected") return "人格提案拒绝：" + jstr(p, "proposal_id", "");
    if (topic == "persona_rollback") return "人格回滚：恢复自版本 " + jstr(p, "restored_from", "");
    if (topic == "role_promoted") return "长期角色：" + jstr(p.value("role", json::object()), "name", "") + "（" + jstr(p, "status", "") + "）";
    if (topic == "role_set") return "角色面具：" + jstr(p.value("role", json::object()), "name", "");
    if (topic == "role_cleared") return "角色面具清除";
    if (topic == "thread_created") return "线程创建：" + jstr(p, "title", "");
    if (topic == "thread_linked") return "线程链接：" + jstr(p, "from_thread", "") + "→" + jstr(p, "to_thread", "");
    if (topic == "prompt_compiled") return "提示词编译：" + jstr(p, "hash", "").substr(0, 12) + "（" + std::to_string(p.value("chars", 0)) + " 字）";
    if (topic == "local_worker_job") return "本地 Worker：" + jstr(p, "kind", "") + " / " + jstr(p, "worker", "");
    if (topic == "feedback") return "反馈：" + utf8_truncate(jstr(p, "text", ""), 80);
    if (topic == "chat_completed") return "回合完成：" + jstr(p.value("provider", json::object()), "mode", "");
    if (topic == "dsh_prepare") return "DSH 上下文准备：" + jstr(p, "thread_id", "");
    if (topic == "dsh_observe") return "DSH 回应写回：" + jstr(p, "assistant_event_id", "");
    if (topic == "ingress_received") return "平台接入：" + jstr(p, "platform", "");
    return topic;
}

json event_delta(const json& e) {
    std::string topic = jstr(e, "topic", "");
    json p = e.value("payload", json::object());
    json d = json::object();
    if (topic == "world_action") {
        d = {{"action_id", p.value("action_id", json(nullptr))}, {"intent", p.value("intent", "")},
             {"target", p.value("target", "")}, {"status", p.value("status", "")},
             {"simulated", p.value("simulated", false)}, {"effects", p.value("effects", json::object())}};
        if (!jstr(p, "observation", "").empty()) d["observation"] = p["observation"];
        if (!jstr(p, "error", "").empty()) d["error"] = p["error"];
        if (jbool(p, "external", false)) d["external"] = true;
    } else if (topic == "world_observed") {
        std::string obs = jstr(p, "observation", jstr(p, "text", ""));
        d = {{"observation_id", p.value("observation_id", json(nullptr))}, {"text", utf8_truncate(obs, 200)},
             {"source", p.value("source", "")}, {"external", p.value("external", false)}};
        if (!jstr(p, "intent", "").empty()) d["intent"] = p["intent"];
        if (!jstr(p, "target", "").empty()) d["target"] = p["target"];
        if (p.contains("noticed")) d["noticed"] = p["noticed"];
    } else if (topic == "mind_thought") {
        d = {{"thought", utf8_truncate(jstr(p, "thought", ""), 400)}, {"doing", utf8_truncate(jstr(p, "doing", ""), 120)},
             {"speech", utf8_truncate(jstr(p, "speech", ""), 200)}};
    } else if (topic == "maintenance_result") {
        d = {{"blocked", jbool(p, "blocked", false)}, {"unhandled", jbool(p, "unhandled", false)},
             {"missing", p.value("missing", json::array())}, {"tools", p.value("tools", json::array())},
             {"world_update", utf8_truncate(jstr(p, "world_update", ""), 400)},
             {"scene_description", utf8_truncate(jstr(p, "scene_description", ""), 300)},
             {"prop_ids", p.value("prop_ids", json::array())}};
    } else if (topic == "maintenance_action") {
        d = {{"tool", jstr(p, "tool", "")}, {"target", jstr(p, "target", "")}, {"status", jstr(p, "status", "")},
             {"effects", p.value("effects", json::object())}, {"observation", utf8_truncate(jstr(p, "observation", ""), 200)}};
    } else if (topic == "prop_registered") {
        d = {{"scene", jstr(p, "scene", "")}, {"reason", jstr(p, "reason", "")}, {"props", p.value("props", json::array())}};
    } else if (topic == "standby_loop") {
        d = {{"started_at", jstr(p, "started_at", "")}, {"planned_wake_at", jstr(p, "planned_wake_at", "")},
             {"woke_at", jstr(p, "woke_at", "")}, {"woke_early", jbool(p, "woke_early", false)},
             {"awake_reason", jstr(p, "awake_reason", "")}, {"quality", jstr(p, "quality", "")},
             {"sleep_minutes", jint(p, "sleep_minutes", 0)}, {"events", p.value("events", json::array())},
             {"world_update", utf8_truncate(jstr(p, "world_update", ""), 400)}};
    } else if (topic == "phone_message_received" || topic == "phone_message_delivered") {
        d = {{"message_id", p.value("message_id", json(nullptr))}, {"platform", p.value("platform", "")},
             {"sender", p.value("sender", "")}, {"content", utf8_truncate(jstr(p, "content", ""), 200)},
             {"kind", p.value("kind", "message")}, {"status", p.value("status", "")},
             {"trigger", p.value("trigger", "")}, {"thread_id", p.value("thread_id", "")}};
    } else if (topic == "memory_written" || topic == "memory_consolidated") {
        d = {{"memory_id", p.value("memory_id", json(nullptr))}, {"kind", p.value("kind", "")},
             {"gist", utf8_truncate(jstr(p, "gist", ""), 200)}, {"source", p.value("source", "")},
             {"roleplay", p.value("roleplay", false)}};
    } else if (topic == "memory_forgotten") {
        d = {{"memory_id", p.value("memory_id", json(nullptr))}, {"reason", p.value("reason", "")}};
    } else if (topic == "memory_corrected") {
        d = {{"memory_id", p.value("memory_id", json(nullptr))}, {"new_gist", utf8_truncate(jstr(p, "new_gist", ""), 200)}};
    } else if (topic == "outbox_enqueued" || topic == "outbox_delivered") {
        d = {{"outbox_id", p.value("outbox_id", json(nullptr))}, {"status", p.value("status", "")}};
        if (p.contains("target")) d["target"] = p["target"];
        if (p.contains("receipt")) d["receipt"] = p["receipt"];
    } else if (topic.rfind("persona_", 0) == 0 || topic == "role_promoted") {
        d = {{"group", p.value("group", "")}, {"field", p.value("field", "")}, {"old", p.value("old", json(nullptr))},
             {"new", p.value("new", json(nullptr))}, {"mode", p.value("mode", "")}, {"status", p.value("status", "")}};
        if (p.contains("version")) d["version"] = p["version"];
        if (p.contains("proposal_id")) d["proposal_id"] = p["proposal_id"];
        if (p.contains("role_id")) d["role_id"] = p["role_id"];
        if (p.contains("restored_from")) d["restored_from"] = p["restored_from"];
    } else if (topic == "action_recorded") {
        d = {{"action_id", p.value("action_id", json(nullptr))}, {"kind", p.value("kind", "")},
             {"intent", p.value("intent", "")}, {"status", p.value("status", "")}, {"error", p.value("error", "")}};
    } else if (topic == "local_worker_job") {
        d = {{"job_id", p.value("job_id", json(nullptr))}, {"kind", p.value("kind", "")},
             {"worker", p.value("worker", "")}, {"fallback", p.value("fallback", false)}};
        if (p.contains("summary")) d["summary"] = p["summary"];
    } else if (topic == "user_message" || topic == "assistant_message") {
        d = {{"text_chars", static_cast<int>(utf8_len(jstr(p, "text", "")))}, {"roleplay", jbool(e, "roleplay", false)},
             {"provider", p.value("provider", json(nullptr))}};
        if (p.contains("citations")) d["citations"] = p["citations"];
        if (p.contains("fallback")) d["fallback"] = p["fallback"];
    } else if (topic == "feedback") {
        d = {{"feedback_id", p.value("feedback_id", json(nullptr))}, {"rating", p.value("rating", json(nullptr))},
             {"verified", p.value("verified", false)}};
    } else if (topic == "thread_created" || topic == "thread_linked" || topic == "role_set" || topic == "role_cleared") {
        d = p;
    } else if (topic == "prompt_compiled") {
        d = {{"prompt_id", p.value("prompt_id", json(nullptr))}, {"hash", p.value("hash", "")},
             {"chars", p.value("chars", 0)}, {"truncated", p.value("truncated", false)}};
    } else if (topic == "chat_completed") {
        d = {{"assistant_event_id", p.value("assistant_event_id", json(nullptr))},
             {"actions", p.value("actions", 0)}, {"actions_failed", p.value("actions_failed", 0)},
             {"memory_writes", p.value("memory_writes", 0)}, {"outbox", p.value("outbox", 0)},
             {"warnings", p.value("warnings", json::array())}};
    } else {
        d = p;
    }
    return d;
}

json timeline_entry(const json& e) {
    return json{
        {"seq", e.value("seq", static_cast<int64_t>(0))},
        {"id", e.value("id", "")},
        {"at", e.value("occurred_at", "")},
        {"known_at", e.value("known_at", "")},
        {"thread_id", e.value("thread_id", json(nullptr))},
        {"topic", e.value("topic", "")},
        {"producer", e.value("producer", "")},
        {"roleplay", e.value("roleplay", false)},
        {"epistemic", event_epistemic(e)},
        {"summary", event_summary(e)},
        {"state_delta", event_delta(e)},
    };
}

std::string emotion_attention(double mood) {
    if (mood < -0.25) return "偏向安抚、修复与风险扫描";
    if (mood > 0.25) return "偏向探索、主动表达与机会";
    return "注意较均衡，先核验再回应";
}

std::string emotion_tendency(double arousal) {
    if (arousal > 0.65) return "反应更快、句子更短";
    if (arousal < 0.35) return "反应更慢、更审慎";
    return "中等节奏、先听后说";
}

}  // namespace

// The helpers above are free functions; the projections below are PersonHub methods.

json PersonHub::pulse_locked() {
    struct Mod {
        std::string name;
        std::string label;
        std::string last_at;
        int64_t count = 0;
    };
    std::vector<Mod> mods = {
        {"sense", "感 / 接收外界信息", "", 0},
        {"self_core", "自我核心（忆·脑·觉·识·我）", "", 0},
        {"time_river", "时间河", "", 0},
        {"world", "世界模型", "", 0},
        {"memory", "忆 / 记忆", "", 0},
        {"brain", "脑 / 推理规划", "", 0},
        {"intuition", "觉 / 本地 Worker", "", 0},
        {"self", "识 / 自省与边界", "", 0},
        {"pulse", "脉 / 异步通信", "", 0},
        {"phone", "手机 / 外部消息", "", 0},
        {"feedback", "反馈", "", 0},
    };
    auto bump = [&](const std::string& name, const std::string& at) {
        for (auto& m : mods) {
            if (m.name == name) {
                m.count++;
                if (m.last_at.empty() || at > m.last_at) m.last_at = at;
                return;
            }
        }
    };
    EventFilter pf;
    pf.limit = 500;
    auto evs = events_.list(pf);
    for (const auto& e : evs) {
        std::string topic = jstr(e, "topic", "");
        std::string at = jstr(e, "occurred_at", "");
        bump("time_river", at);
        if (topic == "user_message" || topic == "ingress_received" || topic == "dsh_prepare") bump("sense", at);
        if (topic == "prompt_compiled" || topic == "chat_completed" || topic == "dsh_prepare" || topic == "assistant_message") bump("self_core", at);
        if (topic == "world_action" || topic == "world_observed") bump("world", at);
        if (topic.rfind("memory_", 0) == 0) bump("memory", at);
        if (topic == "local_worker_job") bump("intuition", at);
        if (topic == "action_recorded" || topic == "world_action" || topic == "chat_completed") bump("brain", at);
        if (topic.rfind("persona_", 0) == 0 || topic == "role_promoted" || topic == "role_set" || topic == "role_cleared") bump("self", at);
        if (topic == "outbox_enqueued" || topic == "outbox_delivered" || topic == "ingress_received") bump("pulse", at);
        if (topic.rfind("phone_", 0) == 0 || topic == "ingress_received") bump("phone", at);
        if (topic == "feedback") bump("feedback", at);
    }
    json modules = json::array();
    for (const auto& m : mods) {
        modules.push_back({{"name", m.name}, {"label", m.label},
                           {"last_at", m.last_at.empty() ? json(nullptr) : json(m.last_at)},
                           {"count", m.count}});
    }
    json stats = outbox_.stats();
    json channels = json::array();
    std::map<std::string, int64_t> pending_by_channel;
    for (const auto& o : outbox_.list("pending", 500)) {
        pending_by_channel[jstr(o.value("target", json::object()), "channel", "unknown")]++;
    }
    for (const auto& [ch, n] : pending_by_channel) channels.push_back({{"channel", ch}, {"pending", n}});
    return json{
        {"ok", true},
        {"now", now_iso()},
        {"modules", modules},
        {"outbox", stats},
        {"pending_outbox", stats.value("pending", 0)},
        {"pending_by_channel", channels},
        {"phone", {{"pending", db_.scalar_int("SELECT COUNT(*) AS n FROM phone_messages WHERE status='pending'")},
                   {"delivered", db_.scalar_int("SELECT COUNT(*) AS n FROM phone_messages WHERE status='delivered'")},
                   {"total", db_.scalar_int("SELECT COUNT(*) AS n FROM phone_messages")}}},
        {"local_jobs", db_.scalar_int("SELECT COUNT(*) AS n FROM local_jobs")},
        {"local_worker_mode", worker_.available() ? "local+fallback" : "heuristic"},
        {"async_note", "脉：各模块可独立收发；所有异步消息经 Outbox/事件日志；动作执行后由感知重新确认结果。"},
    };
}

json PersonHub::pulse() {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    return pulse_locked();
}

json PersonHub::timeline(const std::string& thread_id, int limit, const std::optional<int64_t>& before_seq,
                         bool ai_view) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    if (limit <= 0) limit = 50;
    if (limit > 500) limit = 500;
    const bool mask_phone = ai_view && !phone_held_locked();
    EventFilter f;
    f.thread_id = thread_id;
    // In AI view while the phone is not held, scan a wider window so filtering out
    // phone-gated events does not starve the page.
    f.limit = mask_phone ? 500 : limit;
    f.before_seq = before_seq;
    auto evs = events_.list(f);
    std::reverse(evs.begin(), evs.end());
    auto visible = [](const json& e) {
        std::string topic = jstr(e, "topic", "");
        json p = e.value("payload", json::object());
        if (topic == "phone_message_received" || topic == "phone_message_delivered" ||
            topic == "phone_message_replied") return false;
        if (topic == "ingress_received" &&
            (jstr(p, "gated", "") == "phone" || jbool(p, "queued", false) || jbool(p, "external", false))) return false;
        if (topic == "user_message" && (jstr(p, "source", "") == "phone" || jbool(p, "external", false))) return false;
        // Phone device events (including take/phone_look/phone_reply world actions and
        // the observations they produce) are hidden while the phone is not held; the
        // take observation carries the delivered-message count, so mask by target.
        if (topic == "world_action" && jstr(p, "target", "") == "phone") return false;
        if (topic == "world_observed" && (jstr(p, "target", "") == "phone" ||
            jstr(p, "intent", "").rfind("phone", 0) == 0)) return false;
        return true;
    };
    json items = json::array();
    for (const auto& e : evs) {
        if (mask_phone && !visible(e)) continue;
        items.push_back(timeline_entry(e));
    }
    if (mask_phone && static_cast<int>(items.size()) > limit) {
        items.erase(items.begin(), items.begin() + (static_cast<int>(items.size()) - limit));
    }
    EventFilter total_f = f;
    total_f.before_seq = std::nullopt;
    total_f.limit = 1;
    int64_t total = events_.count(total_f);
    if (mask_phone) {
        // Do not leak how many phone-gated events were hidden.
        total = static_cast<int64_t>(items.size());
    }
    json span = {{"first_at", items.empty() ? json(nullptr) : items.front().value("at", json(nullptr))},
                 {"last_at", items.empty() ? json(nullptr) : items.back().value("at", json(nullptr))}};
    json out = {{"ok", true}, {"items", items}, {"count", items.size()}, {"total", total},
                {"has_more", total > static_cast<int64_t>(items.size())},
                {"thread_id", thread_id.empty() ? json(nullptr) : json(thread_id)},
                {"before_seq", before_seq.has_value() ? json(*before_seq) : json(nullptr)},
                {"span", span}, {"now", now_iso()},
                {"epistemic_note", "亲历=executed/observed/user_said；预测/角色=roleplay/predicted；推断=inferred；待确认/待发=pending；失败=failed。"}};
    if (ai_view) {
        out["view"] = "ai";
        if (mask_phone) out["gated"] = "phone";
    }
    return out;
}

json PersonHub::world_model_locked() {
    json world = world_.look("room", true);
    json observed = world;
    for (auto& o : observed["objects"]) if (o.is_object()) o["epistemic"] = "observed";
    for (auto& c : observed["containers"]) if (c.is_object()) c["epistemic"] = "observed";
    if (observed.contains("observations") && observed["observations"].is_array()) {
        for (auto& o : observed["observations"]) if (o.is_object()) o["epistemic"] = "observed";
    }
    json branches = predict_world_branches(world);
    json roleplay_recent = json::array();
    for (const auto& a : ledger_.list("", 40)) {
        if (jbool(a, "roleplay", false) && roleplay_recent.size() < 6) {
            roleplay_recent.push_back({{"action_id", a.value("id", "")}, {"kind", a.value("kind", "")},
                                       {"intent", a.value("intent", "")}, {"target", a.value("target", json(nullptr))},
                                       {"status", a.value("status", "")}, {"created_at", a.value("created_at", "")},
                                       {"epistemic", "roleplay"}});
        }
    }
    return json{
        {"ok", true},
        {"generated_at", now_iso()},
        {"observed", observed},
        {"predicted_branches", branches},
        {"roleplay_recent", roleplay_recent},
        {"epistemic_rule", "亲历=executed/observed；预测=predicted；角色剧情/模拟=roleplay（不入现实）；动作执行后由感知重新确认结果。"},
        {"extension", {{"hook", "POST /api/ext/world"},
                       {"kinds", json::array({"observation", "action", "state"})},
                       {"description", "3D/embodiment/external-world adapter hook. No built-in 3D renderer; submit observations or report/execute actions, then extend freely."},
                       {"docs", "galaxy_plugin/API.md"}}},
    };
}

json PersonHub::world_model() {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    return world_model_locked();
}

json PersonHub::self_core_locked() {
    json profile = persona_.get();
    json groups = profile["groups"];
    json core = groups.value("core", json::object());
    json temperament = groups.value("temperament", json::object());
    json world = world_.look("room", true);
    json ss = ledger_.self_state("", cfg_.action_limit);
    json roles = persona_.persistent_roles(true);
    json active_role = nullptr;
    auto recent_threads = threads_.list(1);
    if (!recent_threads.empty()) {
        active_role = recent_threads[0].value("active_role", json(nullptr));
    }
    // last user message → L4 heuristic (no job side effects)
    std::string last_user;
    EventFilter rf;
    rf.limit = 40;
    auto recent_events = events_.list(rf);
    for (const auto& e : recent_events) {
        if (jstr(e, "topic", "") == "user_message") {
            last_user = jstr(e.value("payload", json::object()), "text", "");
            break;
        }
    }
    auto cues = extract_cues(last_user);
    json search = memory_.search(last_user, cues, "", 3, false, false);
    std::string gate_tid;
    auto gt = threads_.list(1);
    if (!gt.empty()) gate_tid = gt[0].value("id", "");
    json gate_info = l4_gate_.state(gate_tid);
    json gate_state = gate_info.value("state", json(nullptr));
    json gate_bindings = gate_info.value("bindings", json::array());
    json gate_active = gate_info.value("active_cues", json::array());
    json l4 = worker_.l4_heuristic(last_user, search.value("items", json::array()), ss, world,
                                   gate_state.is_object() ? gate_state : json::object(), profile);
    json memory_items = json::array();
    for (const auto& m : memory_.list("", false, 4)) {
        memory_items.push_back({{"id", m.value("id", "")}, {"kind", m.value("kind", "")},
                                {"gist", utf8_truncate(jstr(m, "gist", ""), 120)},
                                {"epistemic", m.value("source", "user_said")}, {"roleplay", m.value("roleplay", false)}});
    }
    json cue_list = events_.cues("", "", 8);
    json cue_strings = json::array();
    for (const auto& c : cue_list) if (c.is_object()) cue_strings.push_back(c.value("cue", ""));
    json last_prompt = nullptr;
    auto pv = db_.one("SELECT id,version,provider,hash,created_at,metrics_json FROM prompt_versions ORDER BY rowid DESC LIMIT 1");
    if (pv) {
        json metrics = jload(jstr(*pv, "metrics_json", "{}"), json::object());
        last_prompt = {{"id", (*pv)["id"]}, {"version", (*pv)["version"]}, {"provider", (*pv)["provider"]},
                       {"hash", (*pv)["hash"]}, {"chars", metrics.value("total_chars", 0)},
                       {"created_at", (*pv)["created_at"]}};
    }
    int64_t total_events = db_.scalar_int("SELECT COUNT(*) AS n FROM events");
    auto last_ev = db_.one("SELECT occurred_at FROM events ORDER BY rowid DESC LIMIT 1");
    std::string last_at = last_ev ? jstr(*last_ev, "occurred_at", "") : "";
    json timeline_items = json::array();
    EventFilter tf;
    tf.limit = 8;
    auto recent = events_.list(tf);
    std::reverse(recent.begin(), recent.end());
    for (const auto& e : recent) timeline_items.push_back(timeline_entry(e));
    json branches = predict_world_branches(world);
    json provider = {{"configured", cfg_.upstream_configured()},
                     {"mode", cfg_.upstream_configured() ? "upstream" : "mock"},
                     {"main_provider", cfg_.main_provider},
                     {"model", cfg_.upstream_model}};
    json lw = worker_.status();
    double mood = jnum(temperament, "mood", 0.0);
    double arousal = jnum(temperament, "arousal", 0.4);
    double threat = jnum(temperament, "threat_sensitivity", 0.5);
    json emotion = {{"mood", mood}, {"arousal", arousal}, {"threat_sensitivity", threat},
                    {"attention_bias", emotion_attention(mood)},
                    {"response_tendency", emotion_tendency(arousal)},
                    {"note", "情绪影响注意方向与反应倾向；不是免责或表演借口。"}};
    json values = {{"values", core.value("values", json::array())},
                   {"boundaries", core.value("boundaries", json::array())},
                   {"arbitration", json::array({"核心价值/边界参与行动取舍；不新增通用安全/拒绝/许可门禁",
                                                 "core 字段变更只提案，需用户确认；非核心按可塑性缓慢更新",
                                                 "角色剧情动作仅模拟，不改变现实世界",
                                                 "动作失败/未完成如实回读；不虚构执行或记忆",
                                                 "角色剧情/假设/问句/敏感信息不写进现实记忆"})}};
    json time_river = {{"now", now_iso()}, {"total_events", total_events},
                       {"last_event_at", last_at.empty() ? json(nullptr) : json(last_at)},
                       {"recent", timeline_items},
                       {"epistemic_note", "时间河记录状态演变与时空位置；亲历/预测/角色分栏。"}};
    json world_model = {{"observed_counts", {{"objects", world.value("objects", json::array()).size()},
                                             {"containers", world.value("containers", json::array()).size()},
                                             {"observations", world.value("observations", json::array()).size()}}},
                        {"predicted_branches", branches},
                        {"epistemic_rule", "observed/executed 是亲历；predicted 是推演分支；roleplay/simulated 不入现实。"},
                        {"extension_hook", "POST /api/ext/world"}};
    int pending_props = static_cast<int>(db_.scalar_int("SELECT COUNT(*) AS n FROM persona_proposals WHERE status='pending'"));
    json shi = {{"values", core.value("values", json::array())},
                {"boundaries", core.value("boundaries", json::array())},
                {"self_state", ss},
                {"pending_proposals", pending_props},
                {"known_limits", json::array({"不宣称拥有意识或官方 R1 身份", "不虚构执行或记忆",
                                               "角色剧情动作仅模拟", "本地 Worker 失败时降级为启发式并留痕"})},
                {"note", "识：自省与边界。知道刚才做了什么/失败/未完成，知道自己的限制。"}};
    json pulse = pulse_locked();
    return json{
        {"ok", true},
        {"motto", "脑以思，忆以承，觉以应，识以知我。"},
        {"version", "1.0.0"},
        {"time", now_iso()},
        {"core", {
            {"wo", {{"identity", core.value("identity", "Galaxy v0.1")},
                    {"version", profile.value("version", 1)},
                    {"active_role", active_role},
                    {"persistent_roles", [&]() {
                         json names = json::array();
                         for (const auto& r : roles) names.push_back(jstr(r.value("role", json::object()), "name", ""));
                         return names;
                     }()},
                    {"note", "我 = 中枢协调与同一性；不是意识宣称。"}}},
            {"yi", {{"memories_active", db_.scalar_int("SELECT COUNT(*) AS n FROM memory WHERE status='active' AND tombstone=0")},
                    {"memories_total", db_.scalar_int("SELECT COUNT(*) AS n FROM memory")},
                    {"recent", memory_items},
                    {"cues", cue_strings},
                    {"time_river", {{"events", total_events}, {"last_at", last_at.empty() ? json(nullptr) : json(last_at)}}}}},
            {"nao", {{"provider", provider},
                     {"prompt_versions", db_.scalar_int("SELECT COUNT(*) AS n FROM prompt_versions")},
                     {"last_prompt", last_prompt},
                     {"planning", {{"l4_summary", l4.value("summary", "")},
                                   {"recent_actions", ss.value("did", json::array())},
                                   {"pending_outbox", ss.value("pending_outbox", json::array())}}}}},
            {"jue", {{"worker", {{"mode", lw.value("mode", "heuristic")}, {"enabled", lw.value("enabled", false)},
                                 {"provider_configured", lw.value("provider_configured", false)},
                                 {"model", lw.value("model", cfg_.local_model)}}},
                     {"candidates", l4.value("candidates", json::array())},
                     {"tacit", l4.value("tacit", json::object())},
                     {"worker_used", l4.value("worker", "heuristic")},
                     {"memory_gate", gate_state},
                     {"gate_bindings", gate_bindings},
                     {"note", "觉：直觉、技能与修复候选；只作候选，不直接执行/不直接说。L4 门控与线索热度联动；低功耗表层时记忆只是背景影响。"}}},
            {"shi", shi},
        }},
        {"emotion", emotion},
        {"values", values},
        {"time_river", time_river},
        {"world_model", world_model},
        {"pulse", pulse},
        {"l4_gate", {{"state", gate_state}, {"bindings", gate_bindings}, {"active_cues", gate_active},
                     {"note", "L4 记忆入口：L3 恢复层 → L4 绑定层随话题持续性/强度/线索热度逐渐打开；高/低功耗是过思考回路；多数话只走表层，记忆只是背景影响，不是每句必引用。"}}},
        {"feedback_loop", "动作执行后，由感知重新确认结果：world_action → world_observed / action_results → SelfActionState → 下一轮提示词；失败与未完成同样回读。"},
    };
}

json PersonHub::self_core() {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    return self_core_locked();
}

json PersonHub::l4_gate_evaluate(const json& body) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    std::string thread_id = trim(jstr(body, "thread_id", ""));
    if (thread_id.empty()) throw ApiError(400, "bad_request", "thread_id is required");
    std::string text = trim(jstr_any(body, {"text", "message", "content"}, ""));
    std::vector<std::string> cues = extract_cues(text, jstrs(body, "cues"));
    GateOptions go;
    go.thread_id = thread_id;
    go.text = text;
    go.cues = cues;
    go.roleplay = jbool(body, "roleplay", false);
    go.allow_roleplay = jbool(body, "allow_roleplay", false) || go.roleplay;
    go.allow_cross_thread = jbool(body, "allow_cross_thread", false);
    go.persist = jbool(body, "persist", true);
    json res = l4_gate_.prepare(go, memory_);
    res["thread_id"] = thread_id;
    return res;
}

json PersonHub::l4_gate_get(const std::string& thread_id) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    return l4_gate_.state(thread_id);
}

json PersonHub::l4_gate_reset(const std::string& thread_id) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    try {
        return l4_gate_.reset(thread_id);
    } catch (const std::invalid_argument& e) {
        throw ApiError(400, "bad_request", e.what());
    }
}

json PersonHub::ext_world(const json& body) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    std::string source = trim(jstr(body, "source", "external"));
    if (source.empty()) source = "external";
    source = sanitize_id(source, 24);
    std::string kind = to_lower_ascii(trim(jstr(body, "kind", "observation")));
    if (kind.empty()) kind = "observation";
    std::string thread_id = trim(jstr(body, "thread_id", ""));
    bool roleplay = jbool(body, "roleplay", false);
    json payload = body.contains("payload") && body["payload"].is_object() ? body["payload"] : json::object();
    std::string text = trim(jstr(body, "text", jstr(payload, "text", jstr(payload, "summary", ""))));
    std::vector<std::string> event_ids;

    if (kind == "observation" || kind == "state") {
        if (text.empty()) text = kind == "state" ? "外部世界状态更新" : "外部世界观察";
        json observation = nullptr;
        // noticed:false lets an adapter submit a raw external stimulus that only
        // enters the AI's context after a `look` action (perception gating).
        bool noticed = jbool(body, "noticed", true);
        if (kind == "observation") {
            observation = world_.observe(text, thread_id, "external:" + source, jnum(body, "salience", 0.5), noticed);
        }
        EventInput in;
        in.topic = "world_observed";
        in.producer = "ext:" + source;
        in.thread_id = thread_id;
        in.roleplay = roleplay;
        in.cues = extract_cues(text);
        in.payload = {{"text", utf8_truncate(text, 500)}, {"source", source}, {"payload", payload},
                      {"external", true}, {"kind", kind}, {"epistemic", "observed"}, {"noticed", noticed},
                      {"observation_id", observation.is_object() ? observation.value("id", json(nullptr)) : json(nullptr)}};
        json ev = events_.append(in);
        event_ids.push_back(ev["id"]);
        return json{{"ok", true}, {"kind", kind}, {"external", true}, {"source", source},
                    {"thread_id", thread_id.empty() ? json(nullptr) : json(thread_id)},
                    {"event_id", ev["id"]}, {"observation", observation},
                    {"event_ids", event_ids}, {"self_state", ledger_.self_state(thread_id, cfg_.action_limit)}};
    }
    if (kind == "action") {
        std::string intent = trim(jstr(body, "intent", jstr(body.value("action", json::object()), "intent", "")));
        if (intent.empty()) throw ApiError(400, "bad_request", "intent is required for action kind");
        std::string target = normalize_target(jstr(body, "target", jstr(body.value("action", json::object()), "target", "")));
        json params = body.contains("params") && body["params"].is_object() ? body["params"] : json::object();
        if (params.contains("container") && params["container"].is_string())
            params["container"] = normalize_target(params["container"].get<std::string>());
        if (params.contains("to") && params["to"].is_string())
            params["to"] = normalize_target(params["to"].get<std::string>());
        bool report_only = jbool(body, "executed", false);
        json effects = body.contains("effects") && body["effects"].is_object() ? body["effects"] : json::object();
        std::string observation = trim(jstr(body, "observation", text));
        json result;
        std::string status;
        bool ok = true;
        std::string error;
        if (report_only) {
            result = {{"ok", true}, {"status", "executed"}, {"intent", intent}, {"target", target},
                      {"effects", effects}, {"observation", observation}, {"external", true},
                      {"executed_externally", true}};
            status = "executed";
        } else {
            result = execute_action_locked(intent, target, params, thread_id, "ext:" + source, roleplay);
            for (const auto& e : result.value("delivered_event_ids", json::array())) {
                if (e.is_string()) event_ids.push_back(e.get<std::string>());
            }
            ok = jbool(result, "ok", false);
            status = jstr(result, "status", ok ? "executed" : "failed");
            error = jstr(result, "error", "");
            effects = result.value("effects", json::object());
            observation = jstr(result, "observation", observation);
        }
        json action = ledger_.record("world", intent, target, params, status, result, effects, thread_id,
                                     "ext:" + source, roleplay, {}, "", error);
        EventInput in;
        in.topic = "world_action";
        in.producer = "ext:" + source;
        in.thread_id = thread_id;
        in.roleplay = roleplay;
        in.payload = {{"action_id", action["id"]}, {"intent", intent}, {"target", target}, {"params", params},
                      {"status", status}, {"ok", ok}, {"simulated", jbool(result, "simulated", false)},
                      {"roleplay", roleplay}, {"effects", effects}, {"observation", observation},
                      {"error", error}, {"external", true}, {"source", source},
                      {"mode", report_only ? "report" : "execute"}};
        json ev = events_.append(in);
        event_ids.push_back(ev["id"]);
        json observation_obj = nullptr;
        if (!observation.empty() && !report_only) {
            observation_obj = world_.observe(observation, thread_id, "external:" + source, 0.6, true);
            if (ok && !roleplay) {
                EventInput wo;
                wo.topic = "world_observed";
                wo.producer = "ext:" + source;
                wo.thread_id = thread_id;
                wo.cues = extract_cues(observation);
                wo.payload = {{"action_id", action["id"]}, {"intent", intent}, {"target", target},
                              {"observation", observation}, {"source", "external:" + source}, {"external", true}};
                event_ids.push_back(events_.append(wo)["id"]);
            }
        }
        return json{{"ok", ok}, {"kind", "action"}, {"mode", report_only ? "report" : "execute"},
                    {"external", true}, {"source", source},
                    {"thread_id", thread_id.empty() ? json(nullptr) : json(thread_id)},
                    {"intent", intent}, {"target", target}, {"effects", effects},
                    {"observation", observation}, {"error", error.empty() ? json(nullptr) : json(error)},
                    {"action_id", action["id"]}, {"action", action}, {"event_id", ev["id"]},
                    {"observation_row", observation_obj}, {"event_ids", event_ids},
                    {"self_state", ledger_.self_state(thread_id, cfg_.action_limit)}};
    }
    throw ApiError(400, "bad_request", "unknown external world kind: " + kind);
}

json PersonHub::extensions() {
    return json{
        {"ok", true},
        {"name", "galaxy-person"},
        {"version", "1.0.0"},
        {"hooks", json::array({
            {{"name", "world"}, {"method", "POST"}, {"path", "/api/ext/world"},
             {"description", "Small extension hook for 3D/embodiment/external-world adapters: submit observations, state, or executed/execute actions. No built-in 3D renderer; others can integrate and extend."},
             {"kinds", json::array({"observation", "state", "action"})}},
            {{"name", "platform-ingress"}, {"method", "POST"}, {"path", "/api/ingress/{platform}"},
             {"description", "Generic platform ingress (wechat/qq/telegram/discord/slack/cli/custom) with deterministic thread continuity and optional auto outbox."}},
            {{"name", "openai-proxy"}, {"method", "POST"}, {"path", "/v1/chat/completions"},
             {"description", "OpenAI-compatible proxy mode; any client can point base_url here."}},
            {{"name", "dsh-bridge"}, {"method", "POST"}, {"path", "/api/dsh/prepare"},
             {"description", "DSH plugin bridge: prepare context and observe replies; see dsh-galaxy-person."}},
            {{"name", "outbox"}, {"method", "POST"}, {"path", "/api/outbox"},
             {"description", "Unified outbox for async channels; deliver with receipt."}},
            {{"name", "phone-inbox"}, {"method", "GET"}, {"path", "/api/phone"},
             {"description", "Phone-gated external inbox (QQ/Bilibili/WeChat/Telegram/Discord/Slack/SMS/group...): external ingress messages land here and become visible/trigger only after take phone / phone_look; reply via phone_reply/outbox."}},
        })},
        {"notes", "The plugin body is standalone C++; DSH is a thin adapter. Concept-map faculties (忆/脑/觉/识/我) are projections over the same hub, not separate agents."},
    };
}

}  // namespace galaxy
