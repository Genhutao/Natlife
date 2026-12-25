#include "hub.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <iostream>
#include <set>
#include <sstream>

namespace galaxy {

namespace {

std::string bstr(const json& b, const char* key, const std::string& def = "") { return jstr(b, key, def); }
bool bhas(const json& b, const char* key) { return b.is_object() && b.contains(key); }

std::string require_text(const json& b) {
    std::string t = trim(jstr_any(b, {"text", "message", "content"}, ""));
    if (t.empty()) throw ApiError(400, "bad_request", "text is required");
    return t;
}

std::string content_text(const json& v) {
    if (v.is_string()) return v.get<std::string>();
    if (v.is_array()) {
        std::string out;
        for (const auto& part : v) {
            if (part.is_object() && jstr(part, "type", "") == "text" && part.contains("text") && part["text"].is_string()) {
                if (!out.empty()) out += "\n";
                out += part["text"].get<std::string>();
            }
        }
        return out;
    }
    return "";
}

ChatParams parse_chat_params(const json& body, const std::string& default_platform = "web") {
    ChatParams p;
    p.text = require_text(body);
    p.thread_id = bstr(body, "thread_id", "");
    p.title = bstr(body, "title", "");
    p.kind = bstr(body, "kind", "");
    p.platform = bstr(body, "platform", default_platform);
    if (p.platform.empty()) p.platform = default_platform;
    p.user_id = bstr(body, "user_id", "");
    p.has_roleplay = bhas(body, "roleplay");
    if (p.has_roleplay) p.roleplay = jbool(body, "roleplay", false);
    p.has_role = bhas(body, "role");
    if (p.has_role) p.role = body["role"];
    p.cues = jstrs(body, "cues");
    p.allow_cross_thread = jbool(body, "allow_cross_thread", false);
    p.allow_roleplay = jbool(body, "allow_roleplay", false);
    p.provider = bstr(body, "provider", "auto");
    p.max_tokens = jint(body, "max_tokens", 0);
    p.temperature = bhas(body, "temperature") ? jnum(body, "temperature", -1.0) : -1.0;
    p.include_prompt = jbool(body, "include_prompt", false);
    if (bhas(body, "layered")) {
        p.has_layered = true;
        p.layered = jbool(body, "layered", false);
    } else if (to_lower_ascii(bstr(body, "mode", "")) == "layered" || to_lower_ascii(bstr(body, "mode", "")) == "mind") {
        p.has_layered = true;
        p.layered = true;
    }
    p.metadata = body.contains("metadata") && body["metadata"].is_object() ? body["metadata"] : json::object();
    return p;
}

void dedupe_warnings(std::vector<std::string>& w) {
    std::vector<std::string> out;
    std::set<std::string> seen;
    for (const auto& s : w) {
        if (s.empty()) continue;
        if (seen.insert(s).second) out.push_back(s);
    }
    w = out;
}

json sections_summary(const json& sections) {
    json out = json::array();
    if (!sections.is_array()) return out;
    for (const auto& s : sections) {
        if (!s.is_object()) continue;
        out.push_back({{"name", jstr(s, "name", "")}, {"title", jstr(s, "title", "")},
                       {"chars", s.value("chars", 0)}, {"hash", jstr(s, "hash", "")}});
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

json PersonHub::history_from_thread(const std::string& thread_id, bool roleplay, const std::string& exclude_event_id) {
    json out = json::array();
    if (thread_id.empty()) return out;
    auto evs = events_.thread_events(thread_id, 300);
    for (const auto& e : evs) {
        if (!exclude_event_id.empty() && jstr(e, "id", "") == exclude_event_id) continue;
        std::string topic = jstr(e, "topic", "");
        if (topic != "user_message" && topic != "assistant_message") continue;
        if (jbool(e, "roleplay", false) && !roleplay) continue;
        json payload = e.value("payload", json::object());
        std::string content = jstr(payload, "text", "");
        if (content.empty()) continue;
        out.push_back({{"role", topic == "user_message" ? "user" : "assistant"}, {"content", content}});
    }
    return out;
}

json PersonHub::normalize_role_input(const json& raw) {
    if (raw.is_null()) return nullptr;
    if (raw.is_string()) {
        std::string name = trim(raw.get<std::string>());
        if (name.empty()) throw ApiError(400, "bad_request", "role name is required");
        return json{{"name", utf8_truncate(name, 80)}, {"detail", ""}, {"cue", ""}};
    }
    if (raw.is_object()) {
        if (jbool(raw, "clear", false)) return nullptr;
        std::string name = trim(jstr(raw, "name", ""));
        if (name.empty()) throw ApiError(400, "bad_request", "role name is required");
        return json{{"name", utf8_truncate(name, 80)},
                    {"detail", utf8_truncate(trim(jstr(raw, "detail", "")), 300)},
                    {"cue", utf8_truncate(trim(jstr(raw, "cue", "")), 100)}};
    }
    throw ApiError(400, "bad_request", "role must be a string, object or null");
}

json PersonHub::store_prompt_locked(const CompiledPrompt& c, const std::string& provider, const std::string& thread_id,
                                    std::vector<std::string>& event_ids) {
    std::string pid = new_id("prm");
    std::string now = now_iso();
    json metrics = c.metrics;
    metrics["system"] = c.system;
    metrics["messages"] = c.messages;
    db_.exec("INSERT INTO prompt_versions(id,version,provider,hash,sections_json,created_at,metrics_json) VALUES(?,?,?,?,?,?,?)",
             json::array({pid, "1.0", provider, c.hash, jdump(c.sections), now, jdump(metrics)}));
    EventInput in;
    in.topic = "prompt_compiled";
    in.producer = "hub";
    in.thread_id = thread_id;
    in.payload = {{"prompt_id", pid}, {"hash", c.hash}, {"chars", c.chars},
                  {"estimated_tokens", c.estimated_tokens}, {"provider", provider},
                  {"truncated", c.truncated}, {"truncated_sections", c.truncated_sections},
                  {"sections", sections_summary(c.sections)}};
    json ev = events_.append(in);
    event_ids.push_back(ev["id"]);
    return json{{"id", pid}, {"hash", c.hash}, {"chars", c.chars},
                {"estimated_tokens", c.estimated_tokens}, {"truncated", c.truncated},
                {"truncated_sections", c.truncated_sections},
                {"sections", sections_summary(c.sections)}, {"event_id", ev["id"]},
                {"provider", provider}};
}

json PersonHub::emit_local_job_locked(const std::string& kind, const json& result, const std::string& thread_id,
                                      std::vector<std::string>& event_ids) {
    json payload = {{"job_id", result.value("job_id", json(nullptr))}, {"kind", kind},
                    {"worker", result.value("worker", "heuristic")}, {"model", result.value("model", json(nullptr))},
                    {"ms", result.value("ms", 0.0)}, {"fallback", result.value("fallback", false)}};
    if (result.contains("sensitive")) payload["sensitive"] = result["sensitive"];
    if (result.contains("reason")) payload["reason"] = result["reason"];
    if (result.contains("summary")) payload["summary"] = utf8_truncate(jstr(result, "summary", ""), 160);
    if (result.contains("items") && result["items"].is_array()) payload["items"] = result["items"].size();
    if (result.contains("issues") && result["issues"].is_array()) payload["issues"] = result["issues"];
    if (result.contains("candidates") && result["candidates"].is_array()) payload["candidates"] = result["candidates"].size();
    EventInput in;
    in.topic = "local_worker_job";
    in.producer = "local_worker";
    in.thread_id = thread_id;
    in.payload = payload;
    json ev = events_.append(in);
    event_ids.push_back(ev["id"]);
    return ev;
}

void PersonHub::store_memory_items_locked(const std::string& thread_id, bool roleplay, const json& items,
                                          const std::string& origin, bool check_sensitive_local,
                                          json& writes, json& skipped, std::vector<std::string>& warnings,
                                          std::vector<std::string>& event_ids, std::vector<std::string>& action_ids,
                                          json& sensitive_jobs) {
    if (!items.is_array()) return;
    for (const auto& raw : items) {
        if (!raw.is_object()) continue;
        if (writes.size() >= 8) {
            skipped.push_back({{"gist", utf8_truncate(jstr(raw, "gist", ""), 80)}, {"reason", "limit"}, {"origin", origin}});
            continue;
        }
        std::string gist = trim(jstr(raw, "gist", jstr(raw, "text", "")));
        std::string detail = trim(jstr(raw, "detail", ""));
        if (gist.empty()) {
            skipped.push_back({{"gist", ""}, {"reason", "empty"}, {"origin", origin}});
            warnings.push_back("memory_skipped:empty");
            continue;
        }
        if (is_sensitive_text(gist) || is_sensitive_text(detail)) {
            skipped.push_back({{"gist", utf8_truncate(gist, 80)}, {"reason", "sensitive"}, {"origin", origin}});
            warnings.push_back("memory_skipped:sensitive");
            continue;
        }
        bool mem_roleplay = roleplay || jbool(raw, "roleplay", false);
        if (check_sensitive_local && worker_.available()) {
            json sens;
            {
                HubUnlockGuard ug(mu_);
                sens = worker_.classify_sensitive(gist + " " + detail, thread_id);
            }
            if (jbool(sens, "fallback", false)) warnings.push_back("local_worker_fallback:sensitive");
            json sens_ev = emit_local_job_locked("sensitive", sens, thread_id, event_ids);
            sensitive_jobs.push_back({{"job_id", sens.value("job_id", json(nullptr))},
                                      {"worker", sens.value("worker", "heuristic")},
                                      {"sensitive", sens.value("sensitive", false)},
                                      {"event_id", sens_ev["id"]}});
            if (jbool(sens, "sensitive", false)) {
                skipped.push_back({{"gist", utf8_truncate(gist, 80)}, {"reason", "sensitive"}, {"origin", origin}});
                warnings.push_back("memory_skipped:sensitive");
                continue;
            }
        }
        auto dup = memory_.find_duplicate(gist, thread_id, mem_roleplay);
        if (dup) {
            skipped.push_back({{"gist", utf8_truncate(gist, 80)}, {"reason", "duplicate"}, {"origin", origin},
                               {"existing_id", dup->value("id", "")}});
            warnings.push_back("memory_skipped:duplicate");
            continue;
        }
        std::string kind = jstr(raw, "kind", "episode");
        if (kind != "episode" && kind != "claim" && kind != "preference" && kind != "consolidation") kind = "episode";
        std::string source = jstr(raw, "source", origin == "model" ? "model" : "user_said");
        if (source.empty()) source = origin == "model" ? "model" : "user_said";
        std::string epistemic = jstr(raw, "epistemic", "user_said");
        if (epistemic.empty()) epistemic = "user_said";
        std::vector<std::string> cues;
        if (raw.contains("cues")) {
            for (const auto& c : as_string_array(raw["cues"])) cues.push_back(c.get<std::string>());
        }
        try {
            json item = memory_.remember(kind, gist, detail, cues, thread_id, source, epistemic, mem_roleplay,
                                         {{"origin", origin}});
            EventInput me;
            me.topic = "memory_written";
            me.producer = origin == "model" ? "provider" : "local_worker";
            me.thread_id = thread_id;
            me.roleplay = mem_roleplay;
            me.payload = {{"memory_id", item["id"]}, {"kind", item["kind"]}, {"gist", item["gist"]},
                          {"detail", item["detail"]}, {"cues", item["cues"]}, {"source", item["source"]},
                          {"epistemic", item["epistemic"]}, {"roleplay", mem_roleplay}, {"origin", origin}};
            json ev = events_.append(me);
            event_ids.push_back(ev["id"]);
            json act = ledger_.record("memory", "remember", item["id"].get<std::string>(),
                                      {{"kind", item["kind"]}, {"gist", item["gist"]}}, "executed",
                                      {{"memory_id", item["id"]}, {"gist", item["gist"]}},
                                      {{"kind", item["kind"]}}, thread_id, "Galaxy v0.1", mem_roleplay);
            action_ids.push_back(act["id"]);
            writes.push_back({{"id", item["id"]}, {"kind", item["kind"]}, {"gist", item["gist"]},
                              {"status", "stored"}, {"origin", origin}, {"roleplay", mem_roleplay},
                              {"action_id", act["id"]}, {"event_id", ev["id"]}});
        } catch (const std::invalid_argument& e) {
            (void)e;
            skipped.push_back({{"gist", utf8_truncate(gist, 80)}, {"reason", "sensitive"}, {"origin", origin}});
            warnings.push_back("memory_skipped:sensitive");
        }
    }
}

// ---------------------------------------------------------------------------
// context preview
// ---------------------------------------------------------------------------

json PersonHub::context_impl_locked(const json& body, bool ensure_thread) {
    std::string text = trim(jstr_any(body, {"text", "message", "content"}, ""));
    std::string thread_id = trim(bstr(body, "thread_id", ""));
    json thread = nullptr;
    if (!thread_id.empty()) {
        auto t = threads_.get(thread_id);
        if (!t && ensure_thread) {
            std::string title = bstr(body, "title", "");
            if (title.empty()) title = text.empty() ? "新对话" : utf8_truncate(replace_all(text, "\n", " "), 28);
            t = ensure_thread_locked(thread_id, "conversation", title);
            if (t) {
                EventInput te;
                te.topic = "thread_created";
                te.producer = "hub";
                te.thread_id = thread_id;
                te.payload = {{"thread_id", thread_id}, {"title", t->value("title", "")}, {"kind", "conversation"}};
                events_.append(te);
            }
        }
        if (t) thread = *t;
    }
    json role = thread.is_object() ? thread.value("active_role", json(nullptr)) : json(nullptr);
    if (bhas(body, "role")) role = normalize_role_input(body["role"]);
    if (!bhas(body, "role") && !bhas(body, "roleplay") && role.is_object() && looks_role_exit(text)) role = nullptr;
    bool roleplay = bhas(body, "roleplay")
                        ? jbool(body, "roleplay", false)
                        : (looks_roleplay(text) || (role.is_object() && !jstr(role, "name", "").empty()));
    std::vector<std::string> cues = extract_cues(text, jstrs(body, "cues"));
    json history = json::array();
    if (thread.is_object()) history = history_from_thread(thread_id, roleplay || !cfg_.strict_roleplay_isolation);
    if (history.empty() && body.contains("history") && body["history"].is_array()) history = body["history"];
    bool allow_roleplay = roleplay || jbool(body, "allow_roleplay", false) || !cfg_.strict_roleplay_isolation;
    bool allow_cross = jbool(body, "allow_cross_thread", false);
    GateOptions go;
    go.thread_id = thread_id;
    go.text = text;
    go.cues = cues;
    go.roleplay = roleplay;
    go.allow_roleplay = allow_roleplay;
    go.allow_cross_thread = allow_cross;
    go.persist = false;  // preview must not open/decay the real gate
    json gate_res = l4_gate_.prepare(go, memory_);
    json search = gate_res["memory_search"];
    json gate_state = gate_res["state"];
    json world = world_.look("room", true);
    json ss = ledger_.self_state(thread_id, cfg_.action_limit);
    json proj = persona_.projection(role);
    json roles = persona_.persistent_roles(true);
    json links = json::array();
    if (!thread_id.empty()) for (const auto& l : threads_.links(thread_id)) links.push_back(l);
    json l4 = worker_.l4_heuristic(text, search["items"], ss, world, gate_state, proj);
    // Roleplay turns are simulations: do not trigger a network weather sync.
    json env = surroundings_locked(!roleplay);
    bool layered = bhas(body, "layered") ? jbool(body, "layered", false)
                                         : (to_lower_ascii(bstr(body, "mode", "")) == "layered" || cfg_.layered_mind);

    PromptInput pi;
    pi.user_text = text;
    pi.history = history;
    pi.cues = cues;
    if (search.contains("ignored_cues") && search["ignored_cues"].is_array()) {
        for (const auto& c : search["ignored_cues"]) if (c.is_string()) pi.ignored_cues.push_back(c.get<std::string>());
    }
    pi.role = role;
    pi.roleplay = roleplay;
    pi.persona = proj;
    pi.persistent_roles = roles;
    pi.world = world;
    pi.surroundings = env;
    pi.layered = layered;
    pi.phone = phone_prompt_locked(thread_id);
    pi.self_state = ss;
    pi.memory_search = search;
    pi.l4 = l4;
    pi.thread = thread;
    pi.thread_links = links;
    pi.allow_cross_thread = allow_cross;
    pi.extra_system = bstr(body, "extra_system", "");
    pi.max_chars = cfg_.prompt_max_chars;
    pi.max_history_turns = cfg_.max_history_turns;
    pi.max_history_chars = cfg_.max_history_chars;
    CompiledPrompt cp = compile_prompt(pi);
    std::vector<std::string> warnings;
    if (cp.truncated) warnings.push_back("prompt_truncated");
    return json{{"ok", true},
                {"thread_id", thread.is_object() ? json(thread_id) : json(nullptr)},
                {"thread", thread},
                {"roleplay", roleplay},
                {"role", role},
                {"text", text},
                {"cues", cues},
                {"ignored_cues", search.value("ignored_cues", json::array())},
                {"system", cp.system},
                {"messages", cp.messages},
                {"sections", cp.sections},
                {"hash", cp.hash},
                {"chars", cp.chars},
                {"estimated_tokens", cp.estimated_tokens},
                {"truncated", cp.truncated},
                {"truncated_sections", cp.truncated_sections},
                {"memory_search", search},
                {"l4_gate", gate_state},
                {"l4", l4},
                {"environment", env},
                {"layered", layered},
                {"phone", pi.phone},
                {"self_state", ss},
                {"warnings", warnings}};
}

// ---------------------------------------------------------------------------
// chat
// ---------------------------------------------------------------------------

json PersonHub::chat_impl_locked(const ChatParams& p) {
    std::vector<std::string> warnings;
    std::vector<std::string> event_ids;
    std::vector<std::string> action_ids;
    const bool layered = p.has_layered ? p.layered : cfg_.layered_mind;
    std::string tid = p.thread_id;
    if (tid.empty()) tid = new_id("thr");

    json pre_role = p.has_role ? normalize_role_input(p.role) : json(nullptr);
    bool pre_roleplay = p.has_roleplay ? p.roleplay : (looks_roleplay(p.text) || (pre_role.is_object() && !jstr(pre_role, "name", "").empty()));

    auto existing = threads_.get(tid);
    if (!existing) {
        std::string title = trim(p.title);
        if (title.empty()) {
            if (p.platform != "web" && !p.user_id.empty()) title = p.platform + "/" + p.user_id;
            else title = utf8_truncate(replace_all(p.text, "\n", " "), 28);
            if (title.empty()) title = "新对话";
        }
        std::string kind = trim(p.kind);
        if (kind.empty()) kind = pre_roleplay ? "roleplay" : cfg_.default_thread_kind;
        auto t = ensure_thread_locked(tid, kind, title);
        EventInput te;
        te.topic = "thread_created";
        te.producer = "hub";
        te.thread_id = tid;
        te.payload = {{"thread_id", tid}, {"title", t.value("title", title)}, {"kind", kind},
                      {"platform", p.platform}};
        json ev = events_.append(te);
        event_ids.push_back(ev["id"]);
    } else if (!trim(p.title).empty() && jstr(*existing, "title", "") != trim(p.title)) {
        threads_.touch(tid, std::nullopt, trim(p.title));
        EventInput re;
        re.topic = "thread_renamed";
        re.producer = "hub";
        re.thread_id = tid;
        re.payload = {{"title", trim(p.title)}};
        json ev = events_.append(re);
        event_ids.push_back(ev["id"]);
    }

    json active_role = threads_.active_role(tid).value_or(json(nullptr));
    json role = active_role;
    if (p.has_role) {
        json nr = pre_role;
        if (nr.is_null()) {
            threads_.clear_role(tid);
            EventInput re;
            re.topic = "role_cleared";
            re.producer = "hub";
            re.thread_id = tid;
            re.payload = {{"thread_id", tid}};
            json ev = events_.append(re);
            event_ids.push_back(ev["id"]);
        } else {
            threads_.set_role(tid, nr);
            EventInput re;
            re.topic = "role_set";
            re.producer = "hub";
            re.thread_id = tid;
            re.payload = {{"role", nr}};
            json ev = events_.append(re);
            event_ids.push_back(ev["id"]);
        }
        role = nr;
    }
    // Explicit "stop acting / back to normal": leave the short-term role mask
    // (without requiring the caller to send role:null) and return to surface talk.
    if (!p.has_role && !p.has_roleplay && role.is_object() && !jstr(role, "name", "").empty() && looks_role_exit(p.text)) {
        threads_.clear_role(tid);
        EventInput re;
        re.topic = "role_cleared";
        re.producer = "hub";
        re.thread_id = tid;
        re.payload = {{"thread_id", tid}, {"reason", "role_exit"}};
        event_ids.push_back(events_.append(re)["id"]);
        role = nullptr;
    }
    bool roleplay = p.has_roleplay ? p.roleplay : (looks_roleplay(p.text) || (role.is_object() && !jstr(role, "name", "").empty()));

    // Device gating: if the phone is already in hand, any queued external messages
    // are delivered before history/prompt so this turn can see them. When the
    // phone is not held, external messages stay queued on the phone and invisible.
    if (phone_held_locked()) {
        json delivered = phone_deliver_pending_locked("chat_start");
        for (const auto& e : delivered.value("event_ids", json::array())) {
            if (e.is_string()) event_ids.push_back(e.get<std::string>());
        }
    }

    std::vector<std::string> cues = extract_cues(p.text, p.cues);
    json history = history_from_thread(tid, roleplay || !cfg_.strict_roleplay_isolation);
    if (history.empty() && p.external_history.is_array() && !p.external_history.empty()) history = p.external_history;

    EventInput ue;
    ue.topic = "user_message";
    ue.producer = p.platform == "dsh" ? "dsh" : (p.platform == "web" ? "user" : "ingress");
    ue.thread_id = tid;
    ue.cues = cues;
    ue.roleplay = roleplay;
    ue.payload = {{"text", p.text}, {"platform", p.platform}, {"user_id", p.user_id}, {"role", role},
                  {"cues", cues}, {"metadata", p.metadata}, {"roleplay", roleplay}};
    if (p.metadata.is_object()) {
        if (p.metadata.contains("source")) ue.payload["source"] = p.metadata["source"];
        if (p.metadata.contains("phone_message_id")) ue.payload["phone_message_id"] = p.metadata["phone_message_id"];
        if (jbool(p.metadata, "external", false)) ue.payload["external"] = true;
    }
    json user_ev = events_.append(ue);
    event_ids.push_back(user_ev["id"]);
    std::string user_event_id = user_ev["id"];

    bool allow_roleplay = roleplay || p.allow_roleplay || !cfg_.strict_roleplay_isolation;
    bool allow_cross = p.allow_cross_thread;
    GateOptions go;
    go.thread_id = tid;
    go.text = p.text;
    go.cues = cues;
    go.roleplay = roleplay;
    go.allow_roleplay = allow_roleplay;
    go.allow_cross_thread = allow_cross;
    go.persist = true;
    json gate_res = l4_gate_.prepare(go, memory_);
    json search = gate_res["memory_search"];
    json gate_state = gate_res["state"];
    json world = world_.look("room", true);
    json ss = ledger_.self_state(tid, cfg_.action_limit);
    json proj = persona_.projection(role);
    json roles = persona_.persistent_roles(true);
    json links = json::array();
    for (const auto& l : threads_.links(tid)) links.push_back(l);

    json l4;
    {
        // Local Worker may call a local LLM endpoint; do not hold the hub mutex
        // while waiting on network I/O.
        HubUnlockGuard ug(mu_);
        l4 = worker_.l4_brief(p.text, cues, search["items"], ss, world, proj, tid, gate_state);
    }
    if (jbool(l4, "fallback", false)) warnings.push_back("local_worker_fallback:l4");
    json l4_ev = emit_local_job_locked("l4", l4, tid, event_ids);

    PromptInput pi;
    pi.user_text = p.text;
    pi.history = history;
    pi.cues = cues;
    if (search.contains("ignored_cues") && search["ignored_cues"].is_array()) {
        for (const auto& c : search["ignored_cues"]) if (c.is_string()) pi.ignored_cues.push_back(c.get<std::string>());
    }
    pi.role = role;
    pi.roleplay = roleplay;
    pi.persona = proj;
    pi.persistent_roles = roles;
    pi.world = world;
    pi.surroundings = surroundings_locked(!roleplay);
    pi.layered = layered;
    pi.phone = phone_prompt_locked(tid);
    pi.self_state = ss;
    pi.memory_search = search;
    pi.l4 = l4;
    pi.thread = threads_.get(tid).value_or(json(nullptr));
    pi.thread_links = links;
    pi.allow_cross_thread = allow_cross;
    pi.extra_system = p.extra_system;
    pi.max_chars = cfg_.prompt_max_chars;
    pi.max_history_turns = cfg_.max_history_turns;
    pi.max_history_chars = cfg_.max_history_chars;
    ProviderPlan plan = router_.plan(p.provider);
    pi.provider = plan.primary;
    CompiledPrompt cp = compile_prompt(pi);
    if (cp.truncated) warnings.push_back("prompt_truncated");
    json prompt_info = store_prompt_locked(cp, plan.primary, tid, event_ids);

    json messages = json::array();
    messages.push_back({{"role", "system"}, {"content", cp.system}});
    for (const auto& m : cp.messages) messages.push_back(m);
    json meta = json::object();
    ProviderResult pres;
    try {
        // Release the hub mutex while the (possibly slow) model call is in flight so
        // /api/state, /api/events, health checks and other chats are not blocked.
        // The guard reacquires the mutex on scope exit (including exceptions).
        HubUnlockGuard ug(mu_);
        pres = router_.chat(messages, p.provider, p.max_tokens, p.temperature, meta, warnings);
    } catch (const std::exception& e) {
        throw ApiError(502, "provider_error", std::string("provider failed: ") + e.what());
    }
    ParsedOutput parsed = parse_model_output(pres.text);
    for (const auto& w : parsed.warnings) warnings.push_back(w);

    json parsed_json = {{"speech", parsed.speech}, {"actions", parsed.actions},
                        {"memory_writes", parsed.memory_writes}, {"outbox", parsed.outbox},
                        {"state_updates", parsed.state_updates}, {"citations", parsed.citations},
                        {"internal_notes", parsed.internal_notes}};
    if (layered) {
        // Consciousness has no tools: only thought/doing/speech/memory/citations
        // reach the contract validator; actions/outbox/state_updates are ignored
        // (the maintenance layer owns world/outbox execution).
        parsed_json["actions"] = json::array();
        parsed_json["outbox"] = json::array();
        parsed_json["state_updates"] = json::array();
        parsed_json["thought"] = parsed.thought;
        parsed_json["doing"] = parsed.doing;
    }
    json validation;
    {
        HubUnlockGuard ug(mu_);
        validation = worker_.validate_output(parsed_json, world, proj, tid);
    }
    if (jbool(validation, "fallback", false)) warnings.push_back("local_worker_fallback:validate");
    json validation_ev = emit_local_job_locked("validate", validation, tid, event_ids);
    if (validation.contains("issues") && validation["issues"].is_array()) {
        for (const auto& i : validation["issues"]) if (i.is_string()) warnings.push_back("validation:" + i.get<std::string>());
    }
    if (layered) {
        // Layered consciousness may legitimately omit speech; the maintenance
        // world_update becomes the visible result, so this warning is noise.
        warnings.erase(std::remove(warnings.begin(), warnings.end(), "validation:empty_speech"), warnings.end());
    }

    // ---- execute world actions / layered maintenance ----
    json action_results = json::array();
    json executed_actions = json::array();
    int actions_failed = 0;
    json maint_outbox_items = json::array();
    json maint_outbox_ids = json::array();
    std::string thought;
    std::string doing;
    std::string world_update;
    std::string scene_description;
    bool blocked = false;
    bool unhandled = false;
    json maintenance_info = json::object();
    if (layered) {
        // Consciousness layer output: 想 (thought) / 做 (doing). It has no tools;
        // the maintenance layer plans + validates + executes `doing` and returns
        // the world change description / phone screen / blocked scene description.
        thought = parsed.thought;
        doing = parsed.doing;
        if (!parsed.actions.empty()) warnings.push_back("consciousness_actions_ignored");
        if (!parsed.outbox.empty()) warnings.push_back("consciousness_outbox_ignored");
        if (!parsed.state_updates.empty()) warnings.push_back("consciousness_state_updates_ignored");
        if (doing.empty() && !parsed.actions.empty() && parsed.actions[0].is_object()) {
            const json& a0 = parsed.actions[0];
            doing = jstr(a0, "intent", "") + (jstr(a0, "target", "").empty() ? "" : " " + jstr(a0, "target", ""));
            warnings.push_back("doing_derived_from_actions");
        }
        if (doing.empty()) {
            doing = "看看周围";
            warnings.push_back("doing_defaulted");
        }
        parsed.actions = json::array();
        parsed.outbox = json::array();
        parsed.state_updates = json::array();
        EventInput mt;
        mt.topic = "mind_thought";
        mt.producer = "consciousness";
        mt.thread_id = tid;
        mt.roleplay = roleplay;
        mt.payload = {{"thought", utf8_truncate(thought, 1600)}, {"doing", doing},
                      {"speech", utf8_truncate(parsed.speech, 2000)}};
        event_ids.push_back(events_.append(mt)["id"]);
        json mout;
        maintenance_execute_locked(doing, thought, tid, roleplay, event_ids, warnings, action_results,
                                   executed_actions, action_ids, maint_outbox_items, maint_outbox_ids,
                                   actions_failed, mout);
        maintenance_info = mout;
        world_update = jstr(mout, "world_update", "");
        scene_description = jstr(mout, "scene_description", "");
        blocked = jbool(mout, "blocked", false);
        unhandled = jbool(mout, "unhandled", false);
    } else {
        executed_actions = parsed.actions;
        for (size_t i = 0; i < parsed.actions.size(); ++i) {
            const json& a = parsed.actions[i];
            std::string intent = jstr(a, "intent", "");
            std::string target = jstr(a, "target", "");
            json params = a.value("params", json::object());
            if (!params.is_object()) params = json::object();
            json result = execute_action_locked(intent, target, params, tid, "Galaxy v0.1", roleplay);
            for (const auto& e : result.value("delivered_event_ids", json::array())) {
                if (e.is_string()) event_ids.push_back(e.get<std::string>());
            }
            bool ok = jbool(result, "ok", false);
            std::string status = jstr(result, "status", ok ? "executed" : "failed");
            std::string error = jstr(result, "error", "");
            json act = ledger_.record("world", intent, target, params, status, result,
                                      result.value("effects", json::object()), tid, "Galaxy v0.1", roleplay,
                                      {}, "", error);
            action_ids.push_back(act["id"]);
            EventInput we;
            we.topic = "world_action";
            we.producer = "hub";
            we.thread_id = tid;
            we.roleplay = roleplay;
            we.payload = {{"action_id", act["id"]}, {"index", i}, {"intent", intent}, {"target", target},
                          {"params", params}, {"status", status}, {"ok", ok},
                          {"simulated", jbool(result, "simulated", false)}, {"roleplay", roleplay},
                          {"effects", result.value("effects", json::object())},
                          {"observation", jstr(result, "observation", "")}, {"error", error}};
            json wev = events_.append(we);
            event_ids.push_back(wev["id"]);
            std::string obs_text = jstr(result, "observation", "");
            if (ok && !roleplay && !obs_text.empty()) {
                EventInput wo;
                wo.topic = "world_observed";
                wo.producer = "hub";
                wo.thread_id = tid;
                wo.cues = extract_cues(obs_text);
                wo.payload = {{"action_id", act["id"]}, {"intent", intent}, {"target", target},
                              {"observation", obs_text}, {"source", "world_executed"}};
                json wo_ev = events_.append(wo);
                event_ids.push_back(wo_ev["id"]);
            }
            action_results.push_back({{"index", i}, {"intent", intent}, {"target", target}, {"ok", ok},
                                      {"status", status}, {"simulated", jbool(result, "simulated", false)},
                                      {"roleplay", roleplay}, {"effects", result.value("effects", json::object())},
                                      {"observation", jstr(result, "observation", "")}, {"error", error},
                                      {"action_id", act["id"]}, {"ledger_status", status}});
            if (!ok) {
                ++actions_failed;
                warnings.push_back("action_failed:" + intent);
            }
        }
    }

    // ---- memory writes ----
    json memory_writes = json::array();
    json memory_skipped = json::array();
    json memory_ids = json::array();
    json sensitive_jobs = json::array();
    json local_mem;
    {
        HubUnlockGuard ug(mu_);
        local_mem = worker_.extract_memory(p.text, roleplay, tid);
    }
    if (jbool(local_mem, "fallback", false)) warnings.push_back("local_worker_fallback:extract_memory");
    json mem_ev = emit_local_job_locked("extract_memory", local_mem, tid, event_ids);
    store_memory_items_locked(tid, roleplay, local_mem.value("items", json::array()), "local_worker", false,
                              memory_writes, memory_skipped, warnings, event_ids, action_ids, sensitive_jobs);
    store_memory_items_locked(tid, roleplay, parsed.memory_writes, "model", true,
                              memory_writes, memory_skipped, warnings, event_ids, action_ids, sensitive_jobs);
    for (const auto& w : memory_writes) memory_ids.push_back(w.value("id", ""));

    // ---- outbox ----
    json outbox_items = json::array();
    json outbox_ids = json::array();
    for (const auto& o : parsed.outbox) {
        if (outbox_items.size() >= 5) break;
        if (!o.is_object()) continue;
        json target = o.contains("target") && o["target"].is_object() ? o["target"] : json::object();
        std::string channel = jstr(o, "channel", jstr(target, "channel", "web"));
        std::string to = jstr(o, "to", jstr(target, "to", "user"));
        if (channel.empty()) channel = "web";
        if (to.empty()) to = "user";
        if (target.empty()) target = {{"channel", channel}, {"to", to}};
        std::string content = trim(jstr(o, "content", ""));
        if (content.empty()) continue;
        try {
            json item = outbox_.enqueue(target, content, jstr(o, "kind", "reply"), tid, "", {});
            EventInput oe;
            oe.topic = "outbox_enqueued";
            oe.producer = "hub";
            oe.thread_id = tid;
            oe.payload = {{"outbox_id", item["id"]}, {"target", item["target"]}, {"content", item["content"]},
                          {"kind", item["kind"]}, {"status", "pending"}, {"origin", "model"}};
            json oev = events_.append(oe);
            event_ids.push_back(oev["id"]);
            outbox_ids.push_back(item["id"]);
            outbox_items.push_back(item);
        } catch (const std::invalid_argument& e) {
            warnings.push_back("outbox_invalid:" + std::string(e.what()));
        }
    }
    // phone_reply actions enqueue an outbox item inside the action loop; surface it
    // in the chat response too (its outbox_enqueued event was already appended).
    for (const auto& ar : action_results) {
        if (!ar.is_object()) continue;
        json eff = ar.value("effects", json::object());
        std::string oid = jstr(eff, "outbox_id", "");
        if (oid.empty()) continue;
        bool seen = false;
        for (const auto& x : outbox_ids) if (x == oid) seen = true;
        if (seen) continue;
        auto item = outbox_.get(oid);
        if (item) {
            outbox_items.push_back(*item);
            outbox_ids.push_back(oid);
        }
    }
    // Layered maintenance send_message/outbox items (already recorded + enqueued
    // by the maintenance tool; surface them in the chat response too).
    for (const auto& item : maint_outbox_items) {
        if (!item.is_object()) continue;
        std::string oid = jstr(item, "id", "");
        if (oid.empty()) continue;
        bool seen = false;
        for (const auto& x : outbox_ids) if (x == oid) seen = true;
        if (seen) continue;
        outbox_items.push_back(item);
        outbox_ids.push_back(oid);
    }

    // ---- state updates ----
    json state_updates_out = json::array();
    for (const auto& s : parsed.state_updates) {
        if (!s.is_object()) continue;
        std::string group = jstr(s, "group", "");
        std::string field = jstr(s, "field", "");
        std::string reason = jstr(s, "reason", "");
        std::string mode = jstr(s, "mode", "reflection");
        if (mode != "reflection" && mode != "feedback" && mode != "relationship") mode = "reflection";
        std::vector<std::string> evd = {"prompt:" + jstr(prompt_info, "id", "")};
        for (const auto& e : jstrs(s, "evidence")) evd.push_back(e);
        if (group == "relationship" ||
            (group.empty() && (s.contains("closeness") || s.contains("trust") || s.contains("abandonment_sensitivity")))) {
            std::string person = jstr(s, "person", "user");
            if (person.empty()) person = "user";
            json closeness = s.contains("closeness") ? s["closeness"] : (s.contains("closeness_need") ? s["closeness_need"] : json(nullptr));
            json trust = s.contains("trust") ? s["trust"] : (s.contains("trust_default") ? s["trust_default"] : json(nullptr));
            json abandon = s.contains("abandonment_sensitivity") ? s["abandonment_sensitivity"] : json(nullptr);
            if (closeness.is_null() && trust.is_null() && abandon.is_null()) {
                warnings.push_back("state_update_invalid:relationship");
                state_updates_out.push_back({{"group", "relationship"}, {"applied", false}, {"error", "missing relationship values"}});
                continue;
            }
            try {
                json rr = persona_.update_relationship(person, closeness, trust, abandon, tid, reason, evd, false);
                for (const auto& u : rr.value("updated", json::array())) {
                    if (!u.is_object()) continue;
                    bool applied = !jbool(u, "needs_confirmation", false);
                    EventInput pe;
                    pe.producer = "hub";
                    pe.thread_id = tid;
                    pe.topic = applied ? "persona_updated" : "persona_proposed";
                    if (applied) {
                        pe.payload = {{"version", u.value("version", 0)}, {"group", u.value("group", "attachment")},
                                      {"field", u.value("field", "")}, {"old", u.value("old", json(nullptr))},
                                      {"new", u.value("new", json(nullptr))}, {"mode", "relationship"},
                                      {"reason", reason}, {"actor", "hub_reflection"}};
                    } else {
                        pe.payload = {{"proposal_id", u.value("proposal_id", "")}, {"group", u.value("group", "attachment")},
                                      {"field", u.value("field", "")}, {"old", u.value("old", json(nullptr))},
                                      {"new", u.value("new", json(nullptr))}, {"reason", reason},
                                      {"mode", "relationship"}, {"status", "pending"}};
                    }
                    json pev = events_.append(pe);
                    event_ids.push_back(pev["id"]);
                    json act = ledger_.record("persona", applied ? "relationship" : "propose",
                                              person + "." + jstr(u, "field", ""), {{"person", person}},
                                              applied ? "executed" : "pending", u, {}, tid, "Galaxy v0.1", roleplay);
                    action_ids.push_back(act["id"]);
                    json entry = {{"group", u.value("group", "attachment")}, {"field", u.value("field", "")},
                                  {"applied", applied}, {"needs_confirmation", !applied},
                                  {"old", u.value("old", json(nullptr))}, {"new", u.value("new", json(nullptr))},
                                  {"mode", "relationship"}, {"person", person},
                                  {"action_id", act["id"]}, {"event_id", pev["id"]}};
                    if (!applied) entry["proposal_id"] = u.value("proposal_id", "");
                    state_updates_out.push_back(entry);
                }
            } catch (const std::invalid_argument& e) {
                warnings.push_back("state_update_invalid:relationship");
                state_updates_out.push_back({{"group", "relationship"}, {"applied", false}, {"error", e.what()}});
            }
            continue;
        }
        if (group.empty() || field.empty() || !s.contains("value")) {
            std::string label = (group.empty() ? "?" : group) + "." + (field.empty() ? "?" : field);
            warnings.push_back("state_update_invalid:" + label);
            state_updates_out.push_back({{"group", group}, {"field", field}, {"applied", false},
                                         {"error", "missing group/field/value"}});
            continue;
        }
        try {
            json r = persona_.update(group, field, s["value"], mode, reason, evd, false, tid, "hub_reflection");
            bool applied = !jbool(r, "needs_confirmation", false);
            EventInput pe;
            pe.producer = "hub";
            pe.thread_id = tid;
            if (applied) {
                pe.topic = "persona_updated";
                pe.payload = {{"version", r["version"]}, {"group", group}, {"field", field}, {"old", r["old"]},
                              {"new", r["new"]}, {"mode", mode}, {"reason", reason}, {"actor", "hub_reflection"}};
            } else {
                pe.topic = "persona_proposed";
                pe.payload = {{"proposal_id", r["proposal_id"]}, {"group", group}, {"field", field},
                              {"old", r["old"]}, {"new", r["new"]}, {"reason", reason}, {"mode", mode},
                              {"status", "pending"}};
            }
            json pev = events_.append(pe);
            event_ids.push_back(pev["id"]);
            json act = ledger_.record("persona", applied ? "update" : "propose", group + "." + field,
                                      {{"value", s["value"]}}, applied ? "executed" : "pending", r, {},
                                      tid, "Galaxy v0.1", roleplay);
            action_ids.push_back(act["id"]);
            json entry = {{"group", group}, {"field", field}, {"applied", applied},
                          {"needs_confirmation", !applied}, {"old", r["old"]}, {"new", r["new"]},
                          {"mode", mode}, {"action_id", act["id"]}, {"event_id", pev["id"]}};
            if (!applied) entry["proposal_id"] = r["proposal_id"];
            state_updates_out.push_back(entry);
        } catch (const std::invalid_argument& e) {
            warnings.push_back("state_update_invalid:" + group + "." + field);
            state_updates_out.push_back({{"group", group}, {"field", field}, {"applied", false}, {"error", e.what()}});
        }
    }

    // ---- citations ----
    json citations_valid = json::array();
    json citation_details = json::array();
    json unknown_citations = json::array();
    for (const auto& c : parsed.citations) {
        if (!c.is_string()) continue;
        std::string id = trim(c.get<std::string>());
        if (id.empty()) continue;
        auto m = memory_.get(id);
        bool valid = m && jstr(*m, "status", "") == "active" && !jbool(*m, "tombstone", false);
        json detail = {{"id", id}, {"valid", valid}};
        if (valid) {
            detail["gist"] = m->value("gist", "");
            bool exists = false;
            for (const auto& x : citations_valid) if (x == id) exists = true;
            if (!exists) citations_valid.push_back(id);
        } else {
            unknown_citations.push_back(id);
            warnings.push_back("unknown_citation:" + id);
        }
        citation_details.push_back(detail);
    }

    // ---- speech action ----
    // In layered mode the maintenance layer's world_update is the visible
    // result when consciousness has no speech of its own (e.g. a blocked plan
    // returns the scene description).
    std::string final_speech = parsed.speech;
    if (layered) {
        // The maintenance layer's blocked scene description takes precedence over
        // the consciousness's intended speech: the visible result must state that
        // the action did not happen and what is missing (the original speech is
        // preserved in consciousness_speech for audit/debugging).
        if (blocked) final_speech = world_update.empty() ? scene_description : world_update;
        else if (final_speech.empty()) final_speech = world_update;
    }
    json speech_result = {{"text", final_speech}, {"citations", citations_valid},
                          {"internal_notes", parsed.internal_notes},
                          {"chars", static_cast<int>(utf8_len(final_speech))}};
    json speech_act = ledger_.record("speech", "reply", "", json::object(), "executed", speech_result,
                                     {{"chars", static_cast<int>(utf8_len(final_speech))}},
                                     tid, "Galaxy v0.1", roleplay);

    // ---- assistant message ----
    json assistant_payload = {
        {"text", final_speech},
        {"raw", utf8_truncate(pres.text, 8000)},
        {"layered", layered},
        {"thought", thought},
        {"doing", doing},
        {"world_update", world_update},
        {"scene_description", scene_description},
        {"blocked", blocked},
        {"unhandled", unhandled},
        {"consciousness_speech", layered ? parsed.speech : ""},
        {"actions", executed_actions},
        {"action_results", action_results},
        {"action_ids", action_ids},
        {"memory_ids", memory_ids},
        {"outbox_ids", outbox_ids},
        {"citations", citations_valid},
        {"citation_details", citation_details},
        {"unknown_citations", unknown_citations},
        {"state_updates", state_updates_out},
        {"internal_notes", parsed.internal_notes},
        {"provider", meta},
        {"prompt_id", prompt_info["id"]},
        {"prompt_hash", cp.hash},
        {"fallback", parsed.fallback},
        {"fallback_kind", parsed.fallback_kind},
        {"warnings", warnings},
        {"role", role},
        {"roleplay", roleplay},
        {"thread_id", tid},
        {"l4_gate", gate_state},
        {"speech_action_id", speech_act["id"]},
    };
    EventInput ae;
    ae.topic = "assistant_message";
    ae.producer = jstr(meta, "mode", "hub");
    ae.thread_id = tid;
    ae.roleplay = roleplay;
    ae.cues = extract_cues(final_speech);
    ae.payload = assistant_payload;
    json assistant_ev = events_.append(ae);
    event_ids.push_back(assistant_ev["id"]);
    std::string assistant_event_id = assistant_ev["id"];

    json completion_payload = {
        {"assistant_event_id", assistant_event_id},
        {"thread_id", tid},
        {"provider", meta},
        {"layered", layered},
        {"thought", thought},
        {"doing", doing},
        {"world_update", world_update},
        {"blocked", blocked},
        {"unhandled", unhandled},
        {"speech_chars", static_cast<int>(utf8_len(final_speech))},
        {"actions", executed_actions.size()},
        {"actions_failed", actions_failed},
        {"memory_writes", memory_writes.size()},
        {"outbox", outbox_items.size()},
        {"state_updates", state_updates_out.size()},
        {"citations", citations_valid.size()},
        {"warnings", warnings},
        {"prompt_hash", cp.hash},
        {"fallback", parsed.fallback},
        {"fallback_kind", parsed.fallback_kind},
        {"l4_gate", gate_state},
        {"latency_ms", meta.value("latency_ms", 0.0)},
    };
    EventInput ce;
    ce.topic = "chat_completed";
    ce.producer = "hub";
    ce.thread_id = tid;
    ce.payload = completion_payload;
    json completion_ev = events_.append(ce);
    event_ids.push_back(completion_ev["id"]);

    threads_.touch(tid, utf8_truncate(final_speech.empty() ? p.text : final_speech, 300));

    json ss_fresh = ledger_.self_state(tid, cfg_.action_limit);
    dedupe_warnings(warnings);

    json lw = {
        {"l4", {{"worker", l4.value("worker", "heuristic")}, {"model", l4.value("model", json(nullptr))},
                {"summary", l4.value("summary", "")}, {"candidates", l4.value("candidates", json::array())},
                {"job_id", l4.value("job_id", json(nullptr))}, {"ms", l4.value("ms", 0.0)},
                {"fallback", l4.value("fallback", false)}, {"memory_gate", gate_state},
                {"tacit", l4.value("tacit", json::object())},
                {"event_id", l4_ev["id"]}}},
        {"memory", {{"worker", local_mem.value("worker", "heuristic")}, {"model", local_mem.value("model", json(nullptr))},
                    {"job_id", local_mem.value("job_id", json(nullptr))}, {"ms", local_mem.value("ms", 0.0)},
                    {"fallback", local_mem.value("fallback", false)},
                    {"items", static_cast<int>(memory_ids.size())}, {"event_id", mem_ev["id"]}}},
        {"validation", {{"ok", validation.value("ok", false)}, {"issues", validation.value("issues", json::array())},
                        {"worker", validation.value("worker", "heuristic")},
                        {"model", validation.value("model", json(nullptr))},
                        {"job_id", validation.value("job_id", json(nullptr))},
                        {"ms", validation.value("ms", 0.0)}, {"fallback", validation.value("fallback", false)},
                        {"event_id", validation_ev["id"]}}},
    };
    if (!sensitive_jobs.empty()) lw["sensitive"] = sensitive_jobs;

    json prompt_resp = prompt_info;
    if (p.include_prompt) {
        prompt_resp["system"] = cp.system;
        prompt_resp["messages"] = cp.messages;
        prompt_resp["sections"] = cp.sections;
    }

    json event_ids_json = json::array();
    for (const auto& e : event_ids) event_ids_json.push_back(e);
    json env_now = surroundings_locked(!roleplay);
    json missing_out = maintenance_info.value("missing", json::array());
    // Top-level `sleep`: when the maintenance layer ran the standby loop this
    // turn, expose the standby record (from/to/wake reason/events); otherwise the
    // current sleep view. `environment.sleep` always remains the sleep view.
    json sleep_out = env_now.value("sleep", json(nullptr));
    if (maintenance_info.is_object() && maintenance_info.contains("sleep") &&
        maintenance_info["sleep"].is_object()) {
        sleep_out = maintenance_info["sleep"];
    }

    return json{
        {"ok", true},
        {"thread_id", tid},
        {"user_event_id", user_event_id},
        {"event_id", assistant_event_id},
        {"completion_event_id", completion_ev["id"]},
        {"prompt_event_id", prompt_info["event_id"]},
        {"layered", layered},
        {"speech", final_speech},
        {"reply", final_speech},
        {"thought", thought},
        {"doing", doing},
        {"world_update", world_update},
        {"scene_description", scene_description},
        {"blocked", blocked},
        {"unhandled", unhandled},
        {"consciousness_speech", layered ? parsed.speech : ""},
        {"missing", missing_out},
        {"maintenance", maintenance_info},
        {"environment", env_now},
        {"time", env_now.value("time", json(nullptr))},
        {"weather", env_now.value("weather", json(nullptr))},
        {"sleep", sleep_out},
        {"internal_notes", parsed.internal_notes},
        {"roleplay", roleplay},
        {"role", role},
        {"cues", cues},
        {"ignored_cues", search.value("ignored_cues", json::array())},
        {"actions", executed_actions},
        {"action_results", action_results},
        {"memory_writes", memory_writes},
        {"memory_skipped", memory_skipped},
        {"outbox", outbox_items},
        {"state_updates", state_updates_out},
        {"citations", citations_valid},
        {"citation_details", citation_details},
        {"unknown_citations", unknown_citations},
        {"provider", meta},
        {"l4_gate", gate_state},
        {"phone", phone_summary_locked("", "", 20)},
        {"local_worker", lw},
        {"prompt", prompt_resp},
        {"self_state", ss_fresh},
        {"warnings", warnings},
        {"event_ids", event_ids_json},
    };
}

json PersonHub::chat(const json& body) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    ChatParams p = parse_chat_params(body, "web");
    return chat_impl_locked(p);
}

// ---------------------------------------------------------------------------
// ingress / channels
// ---------------------------------------------------------------------------

json PersonHub::ingress(const std::string& raw_platform, const json& body) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    std::string platform = to_lower_ascii(trim(raw_platform));
    platform = sanitize_id(platform, 20);
    if (platform.empty() || platform == "x") platform = "generic";
    ChatParams p = parse_chat_params(body, platform);
    p.platform = platform;
    std::string channel = bstr(body, "channel", "");
    std::string user_id = bstr(body, "user_id", "");
    p.user_id = user_id;
    std::string ext = channel + "|" + user_id;
    std::string tid = bstr(body, "thread_id", "");
    if (tid.empty()) tid = "thr_" + sanitize_id(platform, 16) + "_" + hash_short(ext, 12);
    p.thread_id = tid;
    if (p.title.empty()) p.title = platform + "/" + (user_id.empty() ? "default" : user_id);
    if (p.kind.empty()) p.kind = "platform";
    bool gated = is_phone_gated_platform(platform);
    std::string sender = bstr(body, "sender", bstr(body, "from", bstr(body, "nickname", "")));
    if (sender.empty()) sender = user_id;
    std::string msg_kind = bstr(body, "kind", "message");
    if (msg_kind != "notification") msg_kind = "message";
    std::string ext_msg_id = bstr(body, "message_id", bstr(body, "msg_id", ""));
    std::vector<std::string> event_ids;
    std::string phone_msg_id;
    bool triggered = false;
    json res = json::object();
    std::string formatted_text = p.text;

    if (gated) {
        // External platform message: land on the phone first. It is NOT a direct
        // user turn and does NOT trigger the AI until the AI holds the phone.
        if (!threads_.get(tid)) {
            auto th = ensure_thread_locked(tid, "platform", p.title);
            EventInput te;
            te.topic = "thread_created";
            te.producer = "hub";
            te.thread_id = tid;
            te.payload = {{"thread_id", tid}, {"title", th.value("title", "")}, {"kind", "platform"},
                          {"platform", platform}, {"source", "phone"}};
            event_ids.push_back(events_.append(te)["id"]);
        }
        json meta = p.metadata.is_object() ? p.metadata : json::object();
        meta["channel"] = channel;
        meta["user_id"] = user_id;
        meta["sender"] = sender;
        json msg = phone_enqueue_locked(platform, channel, sender, user_id, p.text, msg_kind, ext_msg_id, tid, meta);
        phone_msg_id = jstr(msg, "id", "");
        if (!phone_held_locked()) {
            EventInput ie;
            ie.topic = "ingress_received";
            ie.producer = "ingress";
            ie.thread_id = tid;
            ie.cues = extract_cues(p.text, p.cues);
            ie.payload = {{"platform", platform}, {"channel", channel}, {"user_id", user_id},
                          {"thread_id", tid}, {"text", utf8_truncate(p.text, 500)},
                          {"queued", true}, {"triggered", false}, {"gated", "phone"},
                          {"message_id", phone_msg_id}, {"sender", sender}, {"kind", msg_kind}};
            json iev = events_.append(ie);
            event_ids.push_back(iev["id"]);
            json summary = phone_summary_locked(tid, "", 20);
            return json{
                {"ok", true}, {"platform", platform}, {"thread_id", tid},
                {"queued", true}, {"triggered", false}, {"gated", "phone"},
                {"message_id", phone_msg_id},
                {"event_id", iev["id"]}, {"event_ids", event_ids},
                {"reply", ""}, {"speech", ""}, {"roleplay", false},
                {"actions", json::array()}, {"action_results", json::array()},
                {"memory_writes", json::array()}, {"outbox", json::array()},
                {"citations", json::array()}, {"warnings", json::array()},
                {"provider", {{"mode", "queued"}}},
                {"phone", summary},
                {"note", "外部消息已落在手机上；AI 拿到手机（take phone / phone_look）后才会看到内容并触发回复。当前手机位置：" + jstr(summary, "location", "?") + "。"},
            };
        }
        // Phone is held: deliver older queued messages, mark this one delivered,
        // then let the external message trigger an AI turn.
        json old = phone_deliver_pending_locked("ingress_trigger", phone_msg_id);
        for (const auto& e : old.value("event_ids", json::array())) if (e.is_string()) event_ids.push_back(e.get<std::string>());
        std::string now = now_iso();
        db_.exec("UPDATE phone_messages SET status='delivered', delivered_at=? WHERE id=?", json::array({now, phone_msg_id}));
        {
            auto ph = db_.one("SELECT state_json FROM world_objects WHERE id='phone'");
            json st = ph ? jload(jstr(*ph, "state_json", "{}"), json::object()) : json::object();
            if (!st.is_object()) st = json::object();
            st["screen"] = "on";
            st["unread"] = static_cast<int>(db_.scalar_int("SELECT COUNT(*) AS n FROM phone_messages WHERE status='pending'"));
            db_.exec("UPDATE world_objects SET state_json=?, version=version+1, updated_at=? WHERE id='phone'",
                     json::array({jdump(st), now}));
        }
        EventInput de;
        de.topic = "phone_message_delivered";
        de.producer = "phone";
        de.thread_id = tid;
        de.cues = extract_cues(p.text);
        de.payload = {{"message_id", phone_msg_id}, {"platform", platform}, {"sender", sender},
                      {"content", utf8_truncate(p.text, 1000)}, {"kind", msg_kind}, {"thread_id", tid},
                      {"trigger", "ingress_trigger"}, {"status", "delivered"}, {"external", true}};
        event_ids.push_back(events_.append(de)["id"]);
        formatted_text = "[" + platform + (sender.empty() ? "" : " " + sender) + "] " + p.text;
        p.text = formatted_text;
        p.metadata = meta;
        p.metadata["phone_message_id"] = phone_msg_id;
        p.metadata["source"] = "phone";
        p.metadata["external"] = true;
        p.metadata["sender"] = sender;
        EventInput ie;
        ie.topic = "ingress_received";
        ie.producer = "ingress";
        ie.thread_id = tid;
        ie.cues = extract_cues(p.text, p.cues);
        ie.payload = {{"platform", platform}, {"channel", channel}, {"user_id", user_id},
                      {"thread_id", tid}, {"text", utf8_truncate(p.text, 500)},
                      {"queued", false}, {"triggered", true}, {"gated", "phone"},
                      {"message_id", phone_msg_id}, {"sender", sender}, {"kind", msg_kind}};
        event_ids.push_back(events_.append(ie)["id"]);
        res = chat_impl_locked(p);
        triggered = true;
    } else {
        // Direct conversation channel (web/dsh/openai/cli/generic): immediate turn.
        EventInput ing_ev;
        ing_ev.topic = "ingress_received";
        ing_ev.producer = "ingress";
        ing_ev.thread_id = tid;
        ing_ev.cues = extract_cues(p.text, p.cues);
        ing_ev.payload = {{"platform", platform}, {"channel", channel}, {"user_id", user_id},
                          {"thread_id", tid}, {"text", utf8_truncate(p.text, 500)},
                          {"queued", false}, {"triggered", true}, {"gated", "direct"}};
        json ing_event = events_.append(ing_ev);
        event_ids.push_back(ing_event["id"]);
        res = chat_impl_locked(p);
        triggered = true;
    }

    bool auto_deliver = jbool(body, "auto_deliver", false);
    bool auto_outbox = jbool(body, "auto_outbox", false) || auto_deliver;
    json outbox_items = res.value("outbox", json::array());
    for (const auto& e : res.value("event_ids", json::array())) if (e.is_string()) event_ids.push_back(e.get<std::string>());
    std::vector<std::string> warnings;
    for (const auto& w : res.value("warnings", json::array())) if (w.is_string()) warnings.push_back(w.get<std::string>());
    bool model_replied = false;
    json model_reply_oids = json::array();
    for (const auto& ar : res.value("action_results", json::array())) {
        if (!ar.is_object()) continue;
        if (jstr(ar, "intent", "") == "phone_reply" && jbool(ar, "ok", false)) {
            model_replied = true;
            std::string oid = jstr(ar.value("effects", json::object()), "outbox_id", "");
            if (!oid.empty()) model_reply_oids.push_back(oid);
        }
    }
    if (auto_outbox) {
        std::string speech = res.value("speech", "");
        if (model_replied) {
            // The model already replied via phone_reply (its outbox item is routed
            // to the platform/sender). Do NOT duplicate its meta speech via auto_outbox.
            if (auto_deliver) {
                for (const auto& oid : model_reply_oids) {
                    std::string o = oid.get<std::string>();
                    auto item_opt = outbox_.get(o);
                    if (!item_opt || jstr(*item_opt, "status", "") != "pending") continue;
                    json target = item_opt->value("target", json::object());
                    std::string ch = jstr(target, "channel", platform);
                    json delivered = outbox_.deliver(o, true, {{"delivered_by", "ingress"}, {"platform", ch}}, "", "ingress");
                    json act = ledger_.record("outbox", "send", ch, target, "executed",
                                              {{"outbox_id", o}, {"receipt", delivered.value("receipt", json::object())}},
                                              {{"channel", ch}}, tid, "ingress", false);
                    EventInput de;
                    de.topic = "outbox_delivered";
                    de.producer = "ingress";
                    de.thread_id = tid;
                    de.payload = {{"outbox_id", o}, {"status", "sent"},
                                  {"receipt", delivered.value("receipt", json::object())},
                                  {"action_id", act["id"]}, {"auto", true}, {"origin", "phone_reply"}};
                    event_ids.push_back(events_.append(de)["id"]);
                    for (auto& x : outbox_items) if (jstr(x, "id", "") == o) x = delivered;
                }
            }
        } else if (!speech.empty()) {
            json target = body.contains("outbox_target") && body["outbox_target"].is_object() ? body["outbox_target"] : json::object();
            std::string ch = jstr(target, "channel", platform);
            std::string to = jstr(target, "to", user_id.empty() ? "default" : user_id);
            if (ch.empty()) ch = platform;
            if (to.empty()) to = "default";
            if (!target.contains("channel") || jstr(target, "channel", "").empty()) target["channel"] = ch;
            if (!target.contains("to")) target["to"] = to;
            try {
                json item = outbox_.enqueue(target, speech, "reply", tid, "", {});
                EventInput oe;
                oe.topic = "outbox_enqueued";
                oe.producer = "ingress";
                oe.thread_id = tid;
                oe.payload = {{"outbox_id", item["id"]}, {"target", item["target"]}, {"content", item["content"]},
                              {"kind", "reply"}, {"status", "pending"}, {"origin", "ingress_auto"}};
                json oev = events_.append(oe);
                event_ids.push_back(oev["id"]);
                if (auto_deliver) {
                    json delivered = outbox_.deliver(item["id"].get<std::string>(), true,
                                                     {{"delivered_by", "ingress"}, {"platform", platform}}, "", "ingress");
                    json act = ledger_.record("outbox", "send", platform, target, "executed",
                                              {{"outbox_id", item["id"]}, {"receipt", delivered.value("receipt", json::object())}},
                                              {{"channel", platform}}, tid, "ingress", false);
                    EventInput de;
                    de.topic = "outbox_delivered";
                    de.producer = "ingress";
                    de.thread_id = tid;
                    de.payload = {{"outbox_id", item["id"]}, {"status", "sent"},
                                  {"receipt", delivered.value("receipt", json::object())},
                                  {"action_id", act["id"]}, {"auto", true}};
                    json dev = events_.append(de);
                    event_ids.push_back(dev["id"]);
                    item = delivered;
                }
                outbox_items.push_back(item);
            } catch (const std::invalid_argument& e) {
                warnings.push_back(std::string("outbox_invalid:") + e.what());
            }
        }
    }
    json event_ids_json = json::array();
    for (const auto& e : event_ids) event_ids_json.push_back(e);
    json out = {
        {"ok", true},
        {"platform", platform},
        {"thread_id", tid},
        {"queued", false},
        {"triggered", triggered},
        {"gated", gated ? "phone" : "direct"},
        {"event_id", res.value("event_id", json(nullptr))},
        {"reply", res.value("speech", "")},
        {"speech", res.value("speech", "")},
        {"roleplay", res.value("roleplay", false)},
        {"actions", res.value("actions", json::array())},
        {"action_results", res.value("action_results", json::array())},
        {"memory_writes", res.value("memory_writes", json::array())},
        {"outbox", outbox_items},
        {"citations", res.value("citations", json::array())},
        {"warnings", warnings},
        {"provider", res.value("provider", json::object())},
        {"event_ids", event_ids_json},
        {"phone", phone_summary_locked(tid, "", 20)},
    };
    if (gated) {
        out["message_id"] = phone_msg_id;
        out["note"] = "手机在手上：外部消息已触发本轮 AI 回复；可用 auto_outbox/auto_deliver 或模型 phone_reply/outbox 回复。";
    }
    return out;
}

json PersonHub::channels() {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    json channels = json::array({
        {{"name", "web"}, {"gating", "direct"}, {"description", "Standalone Web UI and generic HTTP clients"}},
        {{"name", "wechat"}, {"gating", "phone"}, {"description", "WeChat-style adapter; POST /api/ingress/wechat; messages land on the phone inbox (AI must take phone / phone_look first)"}},
        {{"name", "qq"}, {"gating", "phone"}, {"description", "QQ adapter; POST /api/ingress/qq; phone-gated external inbox"}},
        {{"name", "bilibili"}, {"gating", "phone"}, {"description", "Bilibili adapter; POST /api/ingress/bilibili; phone-gated external inbox"}},
        {{"name", "telegram"}, {"gating", "phone"}, {"description", "Telegram adapter; POST /api/ingress/telegram; phone-gated external inbox"}},
        {{"name", "discord"}, {"gating", "phone"}, {"description", "Discord adapter; POST /api/ingress/discord; phone-gated external inbox"}},
        {{"name", "slack"}, {"gating", "phone"}, {"description", "Slack adapter; POST /api/ingress/slack; phone-gated external inbox"}},
        {{"name", "phone"}, {"gating", "phone"}, {"description", "Phone / SMS-style adapter; phone-gated external inbox"}},
        {{"name", "group"}, {"gating", "phone"}, {"description", "Group chat adapter; phone-gated external inbox"}},
        {{"name", "cli"}, {"gating", "direct"}, {"description", "CLI / script adapter"}},
        {{"name", "generic"}, {"gating", "direct"}, {"description", "Any custom direct adapter using POST /api/ingress/generic; external platforms should use their own name to get phone gating"}},
    });
    std::map<std::string, int64_t> pending;
    for (const auto& o : outbox_.list("pending", 500)) {
        std::string ch = jstr(o.value("target", json::object()), "channel", "unknown");
        pending[ch]++;
    }
    json pend = json::array();
    for (const auto& [ch, n] : pending) pend.push_back({{"channel", ch}, {"count", n}});
    return json{{"ok", true}, {"channels", channels}, {"ingress_endpoint", "/api/ingress/{platform}"},
                {"pending_outbox", pend}};
}

// ---------------------------------------------------------------------------
// OpenAI-compatible proxy
// ---------------------------------------------------------------------------

OpenAIResult PersonHub::v1_chat(const json& body) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    if (!body.is_object() || !body.contains("messages") || !body["messages"].is_array()) {
        throw ApiError(400, "bad_request", "messages must be an array");
    }
    std::vector<std::string> system_parts;
    json non_system = json::array();
    for (const auto& m : body["messages"]) {
        if (!m.is_object()) continue;
        std::string role = jstr(m, "role", "");
        std::string content = content_text(m.value("content", json("")));
        if (role == "system" || role == "developer") {
            if (!content.empty()) system_parts.push_back(content);
        } else {
            non_system.push_back({{"role", role.empty() ? "user" : role}, {"content", content}});
        }
    }
    std::string user_text;
    while (!non_system.empty()) {
        const auto& last = non_system.back();
        if (jstr(last, "role", "") == "user" && !trim(jstr(last, "content", "")).empty()) {
            user_text = jstr(last, "content", "");
            // The current turn is appended again by compile_prompt; remove it from
            // external_history so a fresh thread does not get the user message twice.
            non_system.erase(non_system.end() - 1);
            break;
        }
        non_system.erase(non_system.end() - 1);
    }
    if (user_text.empty()) throw ApiError(400, "bad_request", "no user message with text found");
    json external_history = json::array();
    for (const auto& m : non_system) {
        std::string role = jstr(m, "role", "");
        if (role != "user" && role != "assistant") continue;
        std::string content = trim(jstr(m, "content", ""));
        if (content.empty()) continue;
        external_history.push_back({{"role", role}, {"content", content}});
    }
    json g = body.contains("galaxy") && body["galaxy"].is_object() ? body["galaxy"] : json::object();
    ChatParams p;
    p.text = trim(user_text);
    p.thread_id = jstr(g, "thread_id", "");
    if (p.thread_id.empty()) p.thread_id = bstr(body, "_thread_header", "");
    p.title = "OpenAI 代理";
    p.kind = "conversation";
    p.platform = jstr(g, "platform", "openai");
    if (p.platform.empty()) p.platform = "openai";
    p.has_roleplay = g.contains("roleplay");
    if (p.has_roleplay) p.roleplay = jbool(g, "roleplay", false);
    p.has_role = g.contains("role");
    if (p.has_role) p.role = g["role"];
    p.allow_cross_thread = jbool(g, "allow_cross_thread", false);
    p.allow_roleplay = jbool(g, "allow_roleplay", false);
    p.provider = jstr(g, "provider", bstr(body, "provider", "auto"));
    p.max_tokens = jint(body, "max_tokens", 0);
    p.temperature = bhas(body, "temperature") ? jnum(body, "temperature", -1.0) : -1.0;
    p.include_prompt = jbool(g, "include_prompt", false);
    p.external_history = external_history;
    p.extra_system = join(system_parts, "\n\n");
    json res = chat_impl_locked(p);
    json meta = res.value("provider", json::object());
    int pt = meta.value("prompt_tokens", 0);
    int ct = meta.value("completion_tokens", 0);
    if (pt <= 0) pt = std::max(1, res.value("prompt", json::object()).value("estimated_tokens", 1));
    if (ct <= 0) ct = std::max(1, static_cast<int>(utf8_len(res.value("speech", "")) / 2));
    std::string model = bstr(body, "model", "");
    if (model.empty()) model = "galaxy-v0.1";
    long long created = static_cast<long long>(std::time(nullptr));
    std::string cid = "chatcmpl-" + hash_short(jdump(res) + now_iso(), 24);
    std::string speech = res.value("speech", "");
    json galaxy = {
        {"thread_id", res.value("thread_id", "")},
        {"event_id", res.value("event_id", json(nullptr))},
        {"citations", res.value("citations", json::array())},
        {"actions", res.value("actions", json::array())},
        {"action_results", res.value("action_results", json::array())},
        {"memory_writes", res.value("memory_writes", json::array())},
        {"outbox", res.value("outbox", json::array())},
        {"roleplay", res.value("roleplay", false)},
        {"warnings", res.value("warnings", json::array())},
        {"internal_notes_present", !jstr(res, "internal_notes", "").empty()},
        {"provider", meta},
    };
    if (p.include_prompt) galaxy["prompt"] = res.value("prompt", json::object());
    if (jbool(body, "stream", false)) {
        std::string base = "{\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                           std::to_string(created) + ",\"model\":" + jdump(model);
        std::string sse;
        sse += "data: " + base + ",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
        sse += "data: " + base + ",\"choices\":[{\"index\":0,\"delta\":{\"content\":" + jdump(speech) + "},\"finish_reason\":null}]}\n\n";
        json last = jload(base + ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}", json::object());
        last["galaxy"] = galaxy;
        sse += "data: " + jdump(last) + "\n\n";
        sse += "data: [DONE]\n\n";
        OpenAIResult r;
        r.status = 200;
        r.stream = true;
        r.sse = sse;
        return r;
    }
    json response = {
        {"id", cid},
        {"object", "chat.completion"},
        {"created", created},
        {"model", model},
        {"choices", json::array({{{"index", 0},
                                  {"message", {{"role", "assistant"}, {"content", speech}}},
                                  {"finish_reason", "stop"}}})},
        {"usage", {{"prompt_tokens", pt}, {"completion_tokens", ct}, {"total_tokens", pt + ct}}},
        {"galaxy", galaxy},
    };
    OpenAIResult r;
    r.status = 200;
    r.body = response;
    return r;
}

// ---------------------------------------------------------------------------
// DSH bridge
// ---------------------------------------------------------------------------

json PersonHub::dsh_prepare_impl_locked(const json& body) {
    std::string thread_id = trim(bstr(body, "thread_id", ""));
    if (thread_id.empty()) throw ApiError(400, "bad_request", "thread_id is required");
    std::string text = require_text(body);
    std::string idem = bstr(body, "idempotency_key", "");
    std::string session_id = bstr(body, "session_id", "");
    std::vector<std::string> warnings;
    std::vector<std::string> event_ids;
    std::vector<std::string> action_ids;

    json user_ev = nullptr;
    bool reused = false;
    if (!idem.empty()) {
        auto ex = events_.get_by_idempotency(idem);
        if (ex && jstr(*ex, "topic", "") == "user_message") {
            user_ev = *ex;
            reused = true;
        } else if (ex) {
            // The key already belongs to another topic (e.g. a reused observe key):
            // derive a namespaced user key instead of colliding on the UNIQUE key,
            // and stay idempotent for repeats of that derived key.
            std::string alt = idem + ":user";
            auto ex2 = events_.get_by_idempotency(alt);
            if (ex2 && jstr(*ex2, "topic", "") == "user_message") {
                user_ev = *ex2;
                reused = true;
            } else {
                idem = alt;
            }
        }
    }

    auto existing = threads_.get(thread_id);
    if (!existing) {
        std::string title = bstr(body, "title", "");
        if (title.empty()) title = "DSH 对话";
        existing = ensure_thread_locked(thread_id, "conversation", title);
        EventInput te;
        te.topic = "thread_created";
        te.producer = "hub";
        te.thread_id = thread_id;
        te.payload = {{"thread_id", thread_id}, {"title", existing ? existing->value("title", title) : title},
                      {"kind", "conversation"}, {"platform", "dsh"}};
        json ev = events_.append(te);
        event_ids.push_back(ev["id"]);
    }

    json role = threads_.active_role(thread_id).value_or(json(nullptr));
    if (bhas(body, "role")) {
        json nr = normalize_role_input(body["role"]);
        if (nr.is_null()) {
            threads_.clear_role(thread_id);
            EventInput re;
            re.topic = "role_cleared";
            re.producer = "hub";
            re.thread_id = thread_id;
            re.payload = {{"thread_id", thread_id}};
            event_ids.push_back(events_.append(re)["id"]);
        } else {
            threads_.set_role(thread_id, nr);
            EventInput re;
            re.topic = "role_set";
            re.producer = "hub";
            re.thread_id = thread_id;
            re.payload = {{"role", nr}};
            event_ids.push_back(events_.append(re)["id"]);
        }
        role = nr;
    }
    if (!bhas(body, "role") && !bhas(body, "roleplay") && role.is_object() && !jstr(role, "name", "").empty() && looks_role_exit(text)) {
        threads_.clear_role(thread_id);
        EventInput re;
        re.topic = "role_cleared";
        re.producer = "hub";
        re.thread_id = thread_id;
        re.payload = {{"thread_id", thread_id}, {"reason", "role_exit"}};
        event_ids.push_back(events_.append(re)["id"]);
        role = nullptr;
    }
    bool roleplay = bhas(body, "roleplay")
                        ? jbool(body, "roleplay", false)
                        : (looks_roleplay(text) || (role.is_object() && !jstr(role, "name", "").empty()));
    if (!reused && phone_held_locked()) {
        json delivered = phone_deliver_pending_locked("dsh_prepare");
        for (const auto& e : delivered.value("event_ids", json::array())) {
            if (e.is_string()) event_ids.push_back(e.get<std::string>());
        }
    }
    std::vector<std::string> cues = extract_cues(text, jstrs(body, "cues"));
    std::string exclude_id = reused ? jstr(user_ev, "id", "") : "";
    json history = history_from_thread(thread_id, roleplay || !cfg_.strict_roleplay_isolation, exclude_id);

    std::string user_event_id;
    if (!reused) {
        EventInput ue;
        ue.topic = "user_message";
        ue.producer = "dsh";
        ue.thread_id = thread_id;
        ue.cues = cues;
        ue.roleplay = roleplay;
        ue.idempotency_key = idem;
        ue.payload = {{"text", text}, {"platform", "dsh"}, {"session_id", session_id},
                      {"role", role}, {"roleplay", roleplay}, {"source", "dsh"}, {"cues", cues}};
        user_ev = events_.append(ue);
        event_ids.push_back(user_ev["id"]);
        user_event_id = user_ev["id"];
    } else {
        user_event_id = jstr(user_ev, "id", "");
    }

    json memory_writes = json::array();
    json memory_skipped = json::array();
    json memory_ids = json::array();
    json sensitive_jobs = json::array();
    json local_mem = {{"items", json::array()}, {"worker", "heuristic"}, {"model", nullptr},
                      {"fallback", false}, {"job_id", nullptr}, {"ms", 0.0}};
    json mem_ev = nullptr;
    if (!reused) {
        {
            HubUnlockGuard ug(mu_);
            local_mem = worker_.extract_memory(text, roleplay, thread_id);
        }
        if (jbool(local_mem, "fallback", false)) warnings.push_back("local_worker_fallback:extract_memory");
        mem_ev = emit_local_job_locked("extract_memory", local_mem, thread_id, event_ids);
        store_memory_items_locked(thread_id, roleplay, local_mem.value("items", json::array()), "local_worker",
                                  false, memory_writes, memory_skipped, warnings, event_ids, action_ids, sensitive_jobs);
        for (const auto& w : memory_writes) memory_ids.push_back(w.value("id", ""));
    }

    GateOptions go;
    go.thread_id = thread_id;
    go.text = text;
    go.cues = cues;
    go.roleplay = roleplay;
    go.allow_roleplay = roleplay || jbool(body, "allow_roleplay", false) || !cfg_.strict_roleplay_isolation;
    go.allow_cross_thread = jbool(body, "allow_cross_thread", false);
    go.persist = !reused;  // idempotent replay must not open/decay the gate twice
    json gate_res = l4_gate_.prepare(go, memory_);
    json search = gate_res["memory_search"];
    json gate_state = gate_res["state"];
    json world = world_.look("room", true);
    json ss = ledger_.self_state(thread_id, cfg_.action_limit);
    json proj = persona_.projection(role);
    json roles = persona_.persistent_roles(true);
    json links = json::array();
    for (const auto& l : threads_.links(thread_id)) links.push_back(l);
    json l4;
    {
        HubUnlockGuard ug(mu_);
        l4 = worker_.l4_brief(text, cues, search["items"], ss, world, proj, thread_id, gate_state);
    }
    if (jbool(l4, "fallback", false)) warnings.push_back("local_worker_fallback:l4");
    json l4_ev = emit_local_job_locked("l4", l4, thread_id, event_ids);
    json env = surroundings_locked();
    bool layered = bhas(body, "layered") ? jbool(body, "layered", false) : cfg_.layered_mind;

    PromptInput pi;
    pi.user_text = text;
    pi.history = history;
    pi.cues = cues;
    if (search.contains("ignored_cues") && search["ignored_cues"].is_array()) {
        for (const auto& c : search["ignored_cues"]) if (c.is_string()) pi.ignored_cues.push_back(c.get<std::string>());
    }
    pi.role = role;
    pi.roleplay = roleplay;
    pi.persona = proj;
    pi.persistent_roles = roles;
    pi.world = world;
    pi.surroundings = env;
    pi.layered = layered;
    pi.phone = phone_prompt_locked(thread_id);
    pi.self_state = ss;
    pi.memory_search = search;
    pi.l4 = l4;
    pi.thread = existing.value_or(json(nullptr));
    pi.thread_links = links;
    pi.allow_cross_thread = jbool(body, "allow_cross_thread", false);
    pi.extra_system = bstr(body, "extra_system", "");
    pi.max_chars = cfg_.prompt_max_chars;
    pi.max_history_turns = cfg_.max_history_turns;
    pi.max_history_chars = cfg_.max_history_chars;
    pi.provider = "dsh";
    CompiledPrompt cp = compile_prompt(pi);
    if (cp.truncated) warnings.push_back("prompt_truncated");
    json prompt_info = store_prompt_locked(cp, "dsh", thread_id, event_ids);

    EventInput pe;
    pe.topic = "dsh_prepare";
    pe.producer = "dsh";
    pe.thread_id = thread_id;
    pe.payload = {{"thread_id", thread_id}, {"user_event_id", user_event_id},
                  {"prompt_event_id", prompt_info["event_id"]}, {"session_id", session_id},
                  {"reused", reused}, {"hash", cp.hash},
                  {"l4_gate", {{"openness", gate_state.value("openness", 0.0)},
                               {"stage", gate_state.value("stage", "L3-recovery")},
                               {"circuit", gate_state.value("circuit", "low_power")},
                               {"gate_size", gate_state.value("gate_size", 1)},
                               {"l3_count", gate_state.value("l3_count", 0)},
                               {"l4_count", gate_state.value("l4_count", 0)}}}};
    json pev = events_.append(pe);
    event_ids.push_back(pev["id"]);
    dedupe_warnings(warnings);

    json event_ids_json = json::array();
    for (const auto& e : event_ids) event_ids_json.push_back(e);
    json lw_mem = {{"worker", local_mem.value("worker", "heuristic")}, {"model", local_mem.value("model", json(nullptr))},
                   {"job_id", local_mem.value("job_id", json(nullptr))}, {"ms", local_mem.value("ms", 0.0)},
                   {"fallback", local_mem.value("fallback", false)},
                   {"event_id", mem_ev.is_object() ? mem_ev.value("id", json(nullptr)) : json(nullptr)}};
    json dsh_resp = json{
        {"ok", true},
        {"thread_id", thread_id},
        {"user_event_id", user_event_id},
        {"prompt_event_id", prompt_info["event_id"]},
        {"prompt_id", prompt_info["id"]},
        {"reused", reused},
        {"roleplay", roleplay},
        {"role", role},
        {"cues", cues},
        {"ignored_cues", search.value("ignored_cues", json::array())},
        {"sections", cp.sections},
        {"system", cp.system},
        {"messages", cp.messages},
        {"hash", cp.hash},
        {"chars", cp.chars},
        {"estimated_tokens", cp.estimated_tokens},
        {"l4_gate", gate_state},
        {"l4", l4},
        {"environment", env},
        {"layered", layered},
        {"phone", phone_prompt_locked(thread_id)},
        {"memory_search", search},
        {"memory_writes", memory_writes},
        {"memory_skipped", memory_skipped},
        {"self_state", ss},
        {"warnings", warnings},
        {"event_ids", event_ids_json},
        {"local_worker", {{"l4", {{"job_id", l4.value("job_id", json(nullptr))}, {"worker", l4.value("worker", "heuristic")},
                                   {"fallback", l4.value("fallback", false)}, {"memory_gate", gate_state},
                                   {"event_id", l4_ev["id"]}}},
                          {"memory", lw_mem}}},
    };
    return dsh_resp;
}

json PersonHub::dsh_prepare(const json& body) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    return dsh_prepare_impl_locked(body);
}

json PersonHub::dsh_observe_impl_locked(const json& body) {
    std::string thread_id = trim(bstr(body, "thread_id", ""));
    if (thread_id.empty()) throw ApiError(400, "bad_request", "thread_id is required");
    std::string text = require_text(body);
    std::string idem = bstr(body, "idempotency_key", "");
    std::string session_id = bstr(body, "session_id", "");
    std::string model = bstr(body, "model", "");
    std::string provider = bstr(body, "provider", "");
    std::vector<std::string> event_ids;

    if (!idem.empty()) {
        auto ex = events_.get_by_idempotency(idem);
        if (ex && jstr(*ex, "topic", "") == "assistant_message") {
            json payload = ex->value("payload", json::object());
            return json{{"ok", true}, {"thread_id", thread_id}, {"event_id", (*ex)["id"]},
                        {"action_id", payload.value("speech_action_id", json(nullptr))},
                        {"reused", true}, {"self_state", ledger_.self_state(thread_id, cfg_.action_limit)},
                        {"event_ids", json::array()}};
        }
        if (ex) {
            // Key already used by another topic (e.g. a prepare key): derive a
            // namespaced assistant key instead of colliding on the UNIQUE key.
            std::string alt = idem + ":assistant";
            auto ex2 = events_.get_by_idempotency(alt);
            if (ex2 && jstr(*ex2, "topic", "") == "assistant_message") {
                json payload = ex2->value("payload", json::object());
                return json{{"ok", true}, {"thread_id", thread_id}, {"event_id", (*ex2)["id"]},
                            {"action_id", payload.value("speech_action_id", json(nullptr))},
                            {"reused", true}, {"self_state", ledger_.self_state(thread_id, cfg_.action_limit)},
                            {"event_ids", json::array()}};
            }
            idem = alt;
        }
    }
    auto existing = threads_.get(thread_id);
    if (!existing) {
        existing = ensure_thread_locked(thread_id, "conversation", bstr(body, "title", "DSH 对话"));
        EventInput te;
        te.topic = "thread_created";
        te.producer = "hub";
        te.thread_id = thread_id;
        te.payload = {{"thread_id", thread_id}, {"title", existing ? existing->value("title", "DSH 对话") : "DSH 对话"},
                      {"kind", "conversation"}, {"platform", "dsh"}};
        event_ids.push_back(events_.append(te)["id"]);
    }
    bool roleplay = jbool(body, "roleplay", false);
    json action = ledger_.record("speech", "reply", "", json::object(), "executed",
                                 {{"text", text}, {"source", "dsh"}},
                                 {{"chars", static_cast<int>(utf8_len(text))}}, thread_id, "DSH", roleplay);
    EventInput ae;
    ae.topic = "assistant_message";
    ae.producer = "dsh";
    ae.thread_id = thread_id;
    ae.roleplay = roleplay;
    ae.cues = extract_cues(text);
    ae.idempotency_key = idem;
    ae.payload = {{"text", text}, {"model", model}, {"provider", provider}, {"session_id", session_id},
                  {"source", "dsh"}, {"roleplay", roleplay}, {"speech_action_id", action["id"]},
                  {"fallback", false}};
    json aev = events_.append(ae);
    event_ids.push_back(aev["id"]);
    EventInput oe;
    oe.topic = "dsh_observe";
    oe.producer = "dsh";
    oe.thread_id = thread_id;
    oe.payload = {{"assistant_event_id", aev["id"]}, {"action_id", action["id"]}, {"session_id", session_id}};
    json oev = events_.append(oe);
    event_ids.push_back(oev["id"]);
    threads_.touch(thread_id, utf8_truncate(text, 300));
    json event_ids_json = json::array();
    for (const auto& e : event_ids) event_ids_json.push_back(e);
    return json{{"ok", true}, {"thread_id", thread_id}, {"event_id", aev["id"]}, {"action_id", action["id"]},
                {"reused", false}, {"self_state", ledger_.self_state(thread_id, cfg_.action_limit)},
                {"event_ids", event_ids_json}};
}

json PersonHub::dsh_observe(const json& body) {
    std::lock_guard<std::recursive_mutex> lock(mu_);
    return dsh_observe_impl_locked(body);
}

// ---------------------------------------------------------------------------
// local worker run
// ---------------------------------------------------------------------------

json PersonHub::local_worker_run_locked(const json& body) {
    std::string kind = trim(bstr(body, "kind", ""));
    if (kind.empty()) throw ApiError(400, "bad_request", "kind is required");
    std::string thread_id = bstr(body, "thread_id", "");
    std::vector<std::string> warnings;
    std::vector<std::string> event_ids;

    auto finish = [&](const json& result, const json& job, const json& ev, const std::string& warn_kind) {
        if (jbool(result, "fallback", false)) warnings.push_back("local_worker_fallback:" + warn_kind);
        dedupe_warnings(warnings);
        json eids = json::array();
        for (const auto& e : event_ids) eids.push_back(e);
        return json{{"ok", true}, {"kind", kind}, {"result", result}, {"job", job},
                    {"event_id", ev.is_null() ? json(nullptr) : ev.value("id", json(nullptr))},
                    {"warnings", warnings}, {"event_ids", eids}};
    };

    if (kind == "l4") {
        std::string query = bstr(body, "query", "");
        if (query.empty() && !thread_id.empty()) {
            auto evs = events_.thread_events(thread_id, 30);
            for (auto it = evs.rbegin(); it != evs.rend(); ++it) {
                if (jstr(*it, "topic", "") == "user_message") {
                    query = jstr(it->value("payload", json::object()), "text", "");
                    break;
                }
            }
        }
        std::vector<std::string> cues = extract_cues(query, jstrs(body, "cues"));
        GateOptions go;
        go.thread_id = thread_id;
        go.text = query;
        go.cues = cues;
        go.persist = false;  // standalone L4 preview does not mutate the gate
        json gate_res = l4_gate_.prepare(go, memory_);
        json search = gate_res["memory_search"];
        json gate_state = gate_res["state"];
        json world = world_.look("room", true);
        json ss = ledger_.self_state(thread_id, cfg_.action_limit);
        json proj = persona_.projection(nullptr);
        json l4;
        {
            HubUnlockGuard ug(mu_);
            l4 = worker_.l4_brief(query, cues, search["items"], ss, world, proj, thread_id, gate_state);
        }
        json ev = emit_local_job_locked("l4", l4, thread_id, event_ids);
        json job = local_job_by_id(jstr(l4, "job_id", ""));
        return finish(l4, job, ev, "l4");
    }
    if (kind == "extract_memory") {
        std::string text = bstr(body, "text", "");
        if (text.empty()) throw ApiError(400, "bad_request", "text is required");
        bool roleplay = jbool(body, "roleplay", false);
        json r;
        {
            HubUnlockGuard ug(mu_);
            r = worker_.extract_memory(text, roleplay, thread_id);
        }
        json ev = emit_local_job_locked("extract_memory", r, thread_id, event_ids);
        json result = {{"items", r["items"]}, {"worker", r["worker"]}, {"model", r["model"]},
                       {"job_id", r["job_id"]}, {"ms", r["ms"]}, {"fallback", r.value("fallback", false)},
                       {"roleplay_isolated", r.value("roleplay_isolated", false)}};
        return finish(result, local_job_by_id(jstr(r, "job_id", "")), ev, "extract_memory");
    }
    if (kind == "validate") {
        if (!body.contains("parsed") || !body["parsed"].is_object()) {
            throw ApiError(400, "bad_request", "parsed object is required");
        }
        json world = world_.look("room", true);
        json proj = persona_.projection(nullptr);
        json r;
        {
            HubUnlockGuard ug(mu_);
            r = worker_.validate_output(body["parsed"], world, proj, thread_id);
        }
        json ev = emit_local_job_locked("validate", r, thread_id, event_ids);
        json result = {{"ok", r["ok"]}, {"issues", r["issues"]}, {"worker", r["worker"]},
                       {"model", r["model"]}, {"checked", r["checked"]}, {"job_id", r["job_id"]},
                       {"ms", r["ms"]}, {"fallback", r.value("fallback", false)}};
        return finish(result, local_job_by_id(jstr(r, "job_id", "")), ev, "validate");
    }
    if (kind == "consolidate") {
        json r = consolidate_impl_locked(body);
        json result = {{"summary", r["summary"]}, {"items", r["items"]}, {"worker", r["worker"]},
                       {"model", r["model"]}, {"job_id", r["job_id"]}, {"ms", r["ms"]},
                       {"fallback", r.value("fallback", false)}};
        if (r.contains("memory")) result["memory"] = r["memory"];
        for (const auto& e : r.value("event_ids", json::array())) if (e.is_string()) event_ids.push_back(e.get<std::string>());
        for (const auto& w : r.value("warnings", json::array())) if (w.is_string()) warnings.push_back(w.get<std::string>());
        dedupe_warnings(warnings);
        json eids = json::array();
        for (const auto& e : event_ids) eids.push_back(e);
        return json{{"ok", true}, {"kind", kind}, {"result", result}, {"job", r.value("job", json(nullptr))},
                    {"event_id", r.value("job_event_id", json(nullptr))}, {"warnings", warnings},
                    {"event_ids", eids}};
    }
    if (kind == "summarize_actions") {
        json ss = ledger_.self_state(thread_id, cfg_.action_limit);
        json r;
        {
            HubUnlockGuard ug(mu_);
            r = worker_.summarize_actions(ss, thread_id);
        }
        json ev = emit_local_job_locked("summarize_actions", r, thread_id, event_ids);
        json result = {{"summary", r["summary"]}, {"worker", r["worker"]}, {"model", r["model"]},
                       {"job_id", r["job_id"]}, {"ms", r["ms"]}, {"fallback", r.value("fallback", false)}};
        return finish(result, local_job_by_id(jstr(r, "job_id", "")), ev, "summarize_actions");
    }
    if (kind == "sensitive") {
        std::string text = bstr(body, "text", "");
        if (text.empty()) throw ApiError(400, "bad_request", "text is required");
        json r;
        {
            HubUnlockGuard ug(mu_);
            r = worker_.classify_sensitive(text, thread_id);
        }
        json ev = emit_local_job_locked("sensitive", r, thread_id, event_ids);
        json result = {{"sensitive", r["sensitive"]}, {"reason", r["reason"]}, {"worker", r["worker"]},
                       {"model", r["model"]}, {"job_id", r["job_id"]}, {"ms", r["ms"]},
                       {"fallback", r.value("fallback", false)}};
        return finish(result, local_job_by_id(jstr(r, "job_id", "")), ev, "sensitive");
    }
    throw ApiError(400, "bad_request", "unknown local worker kind: " + kind);
}

}  // namespace galaxy
