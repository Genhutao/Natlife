#include "api.hpp"

#include "hub.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace galaxy {

namespace {

namespace fs = std::filesystem;

void check(bool cond, const std::string& what) {
    if (!cond) throw std::runtime_error("CHECK failed: " + what);
}

void check_eq(const std::string& a, const std::string& b, const std::string& what) {
    if (a != b) throw std::runtime_error("CHECK failed: " + what + " (got '" + a + "', want '" + b + "')");
}

void check_near(double a, double b, const std::string& what, double eps = 0.0002) {
    if (std::abs(a - b) > eps) {
        throw std::runtime_error("CHECK failed: " + what + " (got " + std::to_string(a) + ", want " + std::to_string(b) + ")");
    }
}

void write_file(const fs::path& p, const std::string& content) {
    std::ofstream out(p, std::ios::binary);
    out << content;
}

json read_json_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return jload(ss.str(), json::object());
}

}  // namespace

int run_selftest() {
    fs::path tmp = fs::current_path() / ".tmp" / ("galaxy_person_selftest_" + new_id("t"));
    fs::create_directories(tmp);
    int failures = 0;
    std::cout << std::unitbuf;
    auto step = [&](const std::string& name, auto fn) {
        std::cout << "  ... " << name << "\n" << std::flush;
        try {
            fn();
            std::cout << "  [ok] " << name << "\n" << std::flush;
        } catch (const std::exception& e) {
            std::cerr << "  [FAIL] " << name << ": " << e.what() << "\n" << std::flush;
            ++failures;
        }
    };

    try {
        Config cfg;
        cfg.home = tmp.string();
        cfg.upstream_api_key.clear();
        cfg.local_enabled = false;
        cfg.main_provider = "auto";
        cfg.mock_script_path = "";
        cfg.ensure_dirs();
        PersonHub hub(cfg);

        std::cout << "Galaxy Person Hub C++ selftest\n";

        step("cues and roleplay", [&]() {
            auto cues = extract_cues("帮我记住星桥项目预算，明天和“老周”开会");
            bool has_project = false, has_budget = false, has_zhou = false;
            for (const auto& c : cues) {
                if (c == "星桥项目" || c.find("星桥") != std::string::npos) has_project = true;
                if (c == "预算" || c.find("预算") != std::string::npos) has_budget = true;
                if (c == "老周") has_zhou = true;
            }
            check(has_project && has_budget, "cues contain project and budget");
            check(has_zhou, "quoted cue 老周 extracted");
            check(looks_roleplay("请扮演一个骑士"), "roleplay detection");
            check(!looks_roleplay("今天天气不错"), "non-roleplay detection");
            check(looks_role_exit("好了，不用扮演了，恢复正常说话"), "role exit detection");
            check(!looks_roleplay("好了，不用扮演了，恢复正常说话"), "role exit must not auto-detect roleplay");
            check(!looks_role_exit("现在请扮演一个骑士"), "normal roleplay is not an exit");
            check(!looks_roleplay("你现在是什么身份"), "identity question must not auto-enter roleplay");
            check(!looks_roleplay("你叫什么名字"), "name question must not auto-enter roleplay");
            check(!looks_roleplay("你是老师吗？"), "role-noun question must not auto-enter roleplay");
            check(looks_roleplay("你是一位骑士"), "role assignment is roleplay");
            check(looks_roleplay("用骑士的口吻说话"), "tone request is roleplay");
        });

        step("parser: contract, fenced, fallback, target normalization", [&]() {
            auto p = parse_model_output(
                "```json\n{\"speech\":\"好\",\"actions\":[{\"intent\":\"take\",\"target\":\"object:鱼\"}],"
                "\"memory_writes\":[{\"kind\":\"preference\",\"gist\":\"用户喜欢鱼\",\"cues\":[\"鱼\"]}],"
                "\"outbox\":[{\"channel\":\"web\",\"to\":\"user\",\"content\":\"hi\"}],"
                "\"state_updates\":[{\"group\":\"temperament\",\"field\":\"mood\",\"value\":-0.2}],"
                "\"citations\":[\"mem_abc\"],\"internal_notes\":\"note\",\"_hidden\":1}\n```");
            check(!p.fallback, "fenced parsed");
            check_eq(p.speech, "好", "speech");
            check(p.actions.size() == 1 && jstr(p.actions[0], "target", "") == "fridge_fish_01", "target normalized");
            check(p.memory_writes.size() == 1, "memory writes parsed");
            check(p.outbox.size() == 1, "outbox parsed");
            check(p.state_updates.size() == 1, "state updates parsed");
            check(p.citations.size() == 1 && p.citations[0] == "mem_abc", "citations parsed");
            check_eq(p.internal_notes, "note", "internal notes");
            check(!p.actions[0].contains("_hidden"), "hidden keys dropped");
            auto plain = parse_model_output("就是一句普通的话。");
            check(plain.fallback && plain.fallback_kind == "plain_text", "plain fallback");
            check_eq(plain.speech, "就是一句普通的话。", "plain speech");
            auto bad = parse_model_output("{not valid json");
            check(bad.fallback && bad.fallback_kind == "invalid_json", "invalid json fallback");
            auto pref = parse_model_output("{\"actions\":[{\"intent\":\"put\",\"target\":\"书\",\"params\":{\"container\":\"container:pot_01\"}}]}");
            check(!pref.fallback && pref.actions.size() == 1, "object without speech parsed");
            check_eq(jstr(pref.actions[0], "target", ""), "book", "book target");
            check_eq(jstr(pref.actions[0]["params"], "container", ""), "pot", "pot container");
        });

        step("prompt compiler sections + budget", [&]() {
            PromptInput pi;
            pi.user_text = "你好";
            json prof = hub.persona(1, "pending", 1, "")["profile"]["groups"];
            pi.persona = {{"identity", prof["core"]["identity"]}, {"values", prof["core"]["values"]},
                          {"boundaries", prof["core"]["boundaries"]}, {"temperament", prof["temperament"]},
                          {"attachment", prof["attachment"]}, {"social", prof["social"]},
                          {"cognitive", prof["cognitive"]}, {"expression", prof["expression"]},
                          {"drives", prof["drives"]},
                          {"defense", {{"preferred", prof["defense"]["preferred"]}, {"rigidity", prof["defense"]["rigidity"]}}}};
            pi.world = hub.world();
            pi.self_state = hub.self_state("", 8);
            pi.memory_search = {{"items", json::array()}, {"ignored_cues", json::array({"火星殖民地"})}};
            pi.l4 = {{"candidates", json::array()}, {"worker", "heuristic"}, {"summary", ""}};
            pi.role = {{"name", "骑士"}, {"detail", "守桥人"}, {"cue", "剑"}};
            pi.roleplay = true;
            pi.cues = {"星桥项目"};
            pi.max_chars = 7000;
            CompiledPrompt cp = compile_prompt(pi);
            std::vector<std::string> names;
            for (const auto& s : cp.sections) names.push_back(jstr(s, "name", ""));
            for (const char* need : {"persona", "role", "relationship", "thread_cues", "world", "actions", "memory", "l4", "constraints", "output_contract"}) {
                check(std::find(names.begin(), names.end(), need) != names.end(), std::string("section present: ") + need);
            }
            check(cp.system.find("Galaxy v0.1") != std::string::npos, "persona identity in prompt");
            check(cp.system.find("输出契约") != std::string::npos, "contract in prompt");
            check(cp.messages.size() == 1 && jstr(cp.messages[0], "role", "") == "user", "user message in messages");
            check(cp.chars > 0 && cp.hash.size() == 64, "chars/hash");
            PromptInput long_in = pi;
            long_in.max_chars = 900;
            long_in.memory_search = {{"items", json::array()}, {"ignored_cues", json::array()}};
            CompiledPrompt small = compile_prompt(long_in);
            check(small.truncated, "budget truncated flag");
            check(small.chars <= 900, "budget enforced <= 900 (got " + std::to_string(small.chars) + ")");
        });

        step("persona: defaults, core confirmation, plasticity, rollback, long-term role", [&]() {
            json p = hub.persona(50, "pending", 50, "");
            check_eq(jstr(p["profile"]["groups"]["core"], "identity", ""), "Galaxy v0.1", "default identity");
            check(p["profile"]["groups"].size() == 9, "9 persona groups");
            json prop = hub.persona_propose({{"group", "core"}, {"field", "identity"}, {"value", "Nova"}});
            check(jbool(prop, "needs_confirmation", false), "core propose pending");
            check_eq(jstr(hub.persona(50, "pending", 50, "")["profile"]["groups"]["core"], "identity", ""), "Galaxy v0.1", "identity unchanged before confirm");
            json conf = hub.persona_confirm({{"proposal_id", prop["proposal_id"]}, {"approved", true}});
            check(jbool(conf, "approved", false), "proposal approved");
            check_eq(jstr(hub.persona(50, "pending", 50, "")["profile"]["groups"]["core"], "identity", ""), "Nova", "identity changed after confirm");
            json upd = hub.persona_update({{"group", "temperament"}, {"field", "mood"}, {"value", -0.5}, {"mode", "reflection"}});
            check(jbool(upd, "applied", false), "non-core applied");
            check_near(jnum(hub.persona(50, "pending", 50, "")["profile"]["groups"]["temperament"], "mood", 0), -0.15, "mood plasticity -0.15");
            int version_before = upd.value("version", 0);
            json rb = hub.persona_rollback({{"version", version_before}, {"reason", "test rollback"}});
            check(rb.value("restored_from", 0) == version_before, "rollback restored_from");
            check_near(jnum(hub.persona(50, "pending", 50, "")["profile"]["groups"]["temperament"], "mood", 0), 0.0, "mood restored");
            // promote long-term role
            json pr = hub.persona_promote_role({{"name", "守桥人"}, {"detail", "长期守桥"}, {"confirmed", false}});
            check(jbool(pr, "needs_confirmation", false), "promote pending");
            check_eq(jstr(pr["persistent_role"], "status", ""), "pending", "role pending");
            json roles = hub.persona(50, "pending", 50, "");
            bool has_pending = false;
            for (const auto& r : roles["persistent_roles"]) if (jstr(r, "status", "") == "pending") has_pending = true;
            check(has_pending, "pending persistent role listed");
            json prc = hub.persona_confirm({{"proposal_id", pr["proposal"]["proposal_id"]}, {"approved", true}});
            check(prc.contains("persistent_role") && jstr(prc["persistent_role"], "status", "") == "active", "role active after confirm");
            check_eq(jstr(hub.persona(50, "pending", 50, "")["profile"]["groups"]["core"], "identity", ""), "守桥人", "identity is role");
            // rollback to before promotion deactivates role
            json rb2 = hub.persona_rollback({{"version", prc.value("version", 0)}});
            check(rb2.value("roles_updated", 0) >= 1, "rollback updates roles");
            check_eq(jstr(hub.persona(50, "pending", 50, "")["profile"]["groups"]["core"], "identity", ""), "Nova", "identity restored after role rollback");
            // reset identity to Galaxy v0.1 for later tests via confirmed update
            hub.persona_update({{"group", "core"}, {"field", "identity"}, {"value", "Galaxy v0.1"}, {"confirmed", true}});
        });

        step("memory: add, search, sensitive, roleplay, cross-thread, forget, correct", [&]() {
            auto s1 = hub.create_thread({{"title", "星桥项目讨论"}});
            auto s2 = hub.create_thread({{"title", "另一条线程"}});
            std::string t1 = s1["thread"]["id"], t2 = s2["thread"]["id"];
            bool rejected = false;
            try {
                hub.memory_add({{"gist", "我的密码是 abc123"}, {"thread_id", t1}});
            } catch (const ApiError& e) {
                rejected = e.status == 400;
            }
            check(rejected, "sensitive memory rejected");
            json m1 = hub.memory_add({{"kind", "preference"}, {"gist", "用户喜欢清淡的鱼"}, {"cues", json::array({"鱼", "清淡"})}, {"thread_id", t1}});
            std::string mid = m1["item"]["id"];
            json m2 = hub.memory_add({{"kind", "episode"}, {"gist", "星桥项目预算下周确认"}, {"thread_id", t2}});
            json m3 = hub.memory_add({{"kind", "episode"}, {"gist", "角色剧情里的秘密宝藏"}, {"roleplay", true}, {"thread_id", t1}});
            json sr = hub.memory_search({{"query", "星桥项目预算"}, {"thread_id", t1}});
            check(sr["items"].empty(), "cross-thread memory isolated by default");
            json sr_cross = hub.memory_search({{"query", "星桥项目预算"}, {"thread_id", t1}, {"allow_cross_thread", true}});
            check(sr_cross["items"].size() >= 1, "cross-thread allowed search");
            json sr_local = hub.memory_search({{"query", "清淡的鱼"}, {"thread_id", t1}});
            check(sr_local["items"].size() >= 1, "thread-local search finds item");
            json sr_rp = hub.memory_search({{"query", "秘密宝藏"}, {"thread_id", t1}});
            check(sr_rp["items"].empty(), "roleplay memory isolated by default");
            json sr_rp2 = hub.memory_search({{"query", "秘密宝藏"}, {"thread_id", t1}, {"allow_roleplay", true}});
            check(!sr_rp2["items"].empty(), "roleplay memory visible with allow_roleplay");
            json corr = hub.memory_correct({{"id", mid}, {"gist", "用户喜欢清淡的鱼和青菜"}});
            check_eq(jstr(corr["new"], "gist", ""), "用户喜欢清淡的鱼和青菜", "memory corrected");
            check(corr["new"]["metadata"].contains("corrections"), "correction metadata");
            json fg = hub.memory_forget({{"id", mid}, {"reason", "test"}});
            check(jbool(fg, "tombstone", false), "memory forgotten");
            json sr_after = hub.memory_search({{"query", "清淡的鱼"}, {"thread_id", t1}});
            check(sr_after["items"].empty(), "forgotten memory not searchable");
        });

        step("world + actions + outbox", [&]() {
            json w = hub.world();
            check_eq(jstr(w["containers"][0], "id", ""), "fridge", "fridge exists");
            json cook = hub.world_act({{"intent", "cook"}, {"target", "pot"}});
            check(jbool(cook, "ok", false), "cook executed");
            check(cook["action"]["status"] == "executed", "cook ledger executed");
            json w2 = hub.world();
            bool fridge_has_fish = false;
            for (const auto& c : w2["containers"]) {
                if (jstr(c, "id", "") == "fridge") {
                    for (const auto& x : c["inventory"]) if (x == "fridge_fish_01") fridge_has_fish = true;
                }
            }
            check(!fridge_has_fish, "fish removed from fridge");
            json fail = hub.world_act({{"intent", "take"}, {"target", "no_such_object"}});
            check(!jbool(fail, "ok", true), "invalid action failed");
            check_eq(jstr(fail, "status", ""), "failed", "failed status");
            json ss = hub.self_state("", 8);
            check(!ss["failed"].empty(), "failed action in self_state");
            json take = hub.world_act({{"intent", "take"}, {"target", "book"}});
            check(jbool(take, "ok", false), "take book");
            json put = hub.world_act({{"intent", "put"}, {"target", "book"}, {"params", {{"container", "pot"}}}});
            check(jbool(put, "ok", false), "put book into pot");
            json badput = hub.world_act({{"intent", "put"}, {"target", "book"}, {"params", {{"container", "pot"}}}});
            check(!jbool(badput, "ok", true), "put not-held book fails");
            json rp = hub.world_act({{"intent", "take"}, {"target", "phone"}, {"roleplay", true}});
            check(jbool(rp, "ok", false) && jbool(rp, "simulated", false), "roleplay simulated");
            json w3 = hub.world();
            bool phone_held = false;
            for (const auto& o : w3["objects"]) if (jstr(o, "id", "") == "phone" && jstr(o, "location", "") == "held") phone_held = true;
            check(!phone_held, "roleplay did not move phone");
            json ob = hub.outbox_enqueue({{"channel", "web"}, {"to", "user"}, {"content", "hello"}});
            std::string oid = ob["item"]["id"];
            check_eq(jstr(ob["item"], "status", ""), "pending", "outbox pending");
            json del = hub.outbox_deliver(oid, {{"success", true}, {"receipt", {{"msg_id", "m1"}}}});
            check(jbool(del, "ok", false) && jstr(del["item"], "status", "") == "sent", "outbox delivered");
            json del2 = hub.outbox_deliver(oid, {{"success", true}});
            check(jbool(del2, "already_final", false), "outbox already final");
            json ob2 = hub.outbox_enqueue({{"channel", "qq"}, {"to", "u"}, {"content", "retry"}});
            json delf = hub.outbox_deliver(ob2["item"]["id"], {{"success", false}, {"error", "net down"}});
            check(!jbool(delf, "ok", true) && jstr(delf["item"], "status", "") == "failed", "outbox failed delivery recorded");
        });

        step("default mock chat: read action + self-state readback + prompt versions", [&]() {
            json r = hub.chat({{"text", "打开书读一会儿吧"}, {"thread_id", ""}});
            check(jbool(r, "ok", false), "chat ok");
            check_eq(jstr(r["provider"], "mode", ""), "mock", "mock provider");
            check(r["action_results"].size() == 1 && jbool(r["action_results"][0], "ok", false), "read action ok");
            check(r["speech"].get<std::string>().find("书") != std::string::npos, "speech about book");
            std::string tid = r["thread_id"];
            check(!tid.empty(), "thread id");
            json ctx = hub.context({{"thread_id", tid}, {"text", "你刚才做了什么？"}});
            check(ctx["system"].get<std::string>().find("read") != std::string::npos ||
                  ctx["system"].get<std::string>().find("翻开书") != std::string::npos,
                  "self-state in next prompt");
            json r2 = hub.chat({{"text", "你还记得吗？"}, {"thread_id", tid}});
            check(jbool(r2, "ok", false), "second turn ok");
            json td = hub.thread_detail(tid, 100);
            check(td["events"].size() >= 8, "thread event log populated");
            json evs = hub.events(EventFilter{});
            check(evs["count"].get<int>() >= 8, "events list populated");
            check(evs["total"].get<int64_t>() >= 8, "events total");
            EventFilter f;
            f.thread_id = tid;
            f.category = "world";
            json wev = hub.events(f);
            check(wev["count"].get<int>() >= 1, "world category filter");
            check(hub.cues(tid, "", 50)["count"].get<int>() >= 1, "cues endpoint");
            check(!hub.prompts(20)["items"].empty(), "prompt versions stored");
            auto pv = hub.prompt_get(hub.prompts(1)["items"][0]["id"].get<std::string>());
            check(pv["prompt"]["system"].get<std::string>().find("输出契约") != std::string::npos, "stored prompt system");
            check(!pv["prompt"]["sections"].empty(), "stored prompt sections");
        });

        step("scripted contract chat: actions/memory/outbox/state_updates/roleplay/failure", [&]() {
            // Add a memory for citation test.
            json mem = hub.memory_add({{"kind", "claim"}, {"gist", "星桥项目预算为 120 万"}, {"cues", json::array({"星桥项目", "预算"})}});
            std::string mid = mem["item"]["id"];
            fs::path script_path = tmp / "script1.json";
            json script = json::array({
                {{"speech", "我记下了，也把书拿起来了。"},
                 {"actions", json::array({{{"intent", "take"}, {"target", "book"}},
                                          {{"intent", "take"}, {"target", "no_such"}}})},
                 {"memory_writes", json::array({{{"kind", "preference"}, {"gist", "用户喜欢清淡口味"}, {"cues", json::array({"口味"})}}})},
                 {"outbox", json::array({{{"channel", "web"}, {"to", "user"}, {"content", "已经做好啦"}}})},
                 {"state_updates", json::array({{{"group", "temperament"}, {"field", "mood"}, {"value", -0.2}},
                                                {{"group", "relationship"}, {"person", "user"}, {"closeness", 0.8}, {"trust", 0.9}}})},
                 {"citations", json::array({mid, "mem_0000000000000000"})},
                 {"internal_notes", "内部：测试脚本"}},
                {{"speech", "角色里的我把手机拿起来了。"},
                 {"actions", json::array({{{"intent", "take"}, {"target", "phone"}}})},
                 {"internal_notes", "roleplay note"}},
                {{"speech", "好。"},
                 {"actions", json::array({{{"intent", "unknown_thing"}}})},
                 {"memory_writes", json::array({{{"kind", "episode"}, {"gist", "用户密码是 123456"}}})}},
                "```json\n{\"speech\":\"围栏里的话\",\"actions\":[],\"memory_writes\":[],\"outbox\":[],\"state_updates\":[],\"citations\":[]}\n```",
                "这是纯文本降级。"
            });
            write_file(script_path, jdump(script));
            Config cfg2 = cfg;
            cfg2.mock_script_path = script_path.string();
            PersonHub hub2(cfg2);
            json r = hub2.chat({{"text", "做条鱼吧，口味清淡一点"}, {"thread_id", ""}});
            check(jbool(r, "ok", false), "scripted chat ok");
            check_eq(jstr(r, "internal_notes", ""), "内部：测试脚本", "internal notes returned in admin chat");
            check(r["actions"].size() == 2, "2 actions parsed");
            check(r["action_results"].size() == 2, "2 action results");
            check(jbool(r["action_results"][0], "ok", false), "take book ok");
            check(!jbool(r["action_results"][1], "ok", true), "unknown action failed");
            check(r["memory_writes"].size() == 1, "one memory written");
            check(r["outbox"].size() == 1, "one outbox item");
            check(r["state_updates"].size() == 3, "mood + 2 relationship entries");
            bool mood_ok = false, rel_ok = false;
            for (const auto& u : r["state_updates"]) {
                if (jstr(u, "field", "") == "mood") {
                    mood_ok = jbool(u, "applied", false);
                    check_near(jnum(u, "old", 0), 0.0, "mood old");
                    check_near(jnum(u, "new", 0), -0.06, "mood new");
                }
                if (jstr(u, "field", "") == "closeness_need") {
                    rel_ok = jbool(u, "applied", false);
                    check_near(jnum(u, "new", 0), 0.59, "closeness scaled");
                }
            }
            check(mood_ok && rel_ok, "state updates applied with plasticity");
            check(r["citations"].size() == 1 && r["citations"][0] == mid, "valid citation kept");
            check(r["unknown_citations"].size() == 1, "unknown citation reported");
            check(r["citation_details"].size() == 2, "citation details include both");
            bool warn_unknown = false, warn_action = false, warn_sensitive = false;
            for (const auto& w : r["warnings"]) {
                std::string s = w.get<std::string>();
                if (s.rfind("unknown_citation:", 0) == 0) warn_unknown = true;
                if (s.rfind("action_failed:", 0) == 0) warn_action = true;
            }
            check(warn_unknown, "unknown_citation warning");
            check(warn_action, "action_failed warning");
            // self-state readback includes failure and did
            json ss = r["self_state"];
            check(!ss["failed"].empty(), "failed action in self_state after scripted chat");
            std::string tid = r["thread_id"];
            json ctx = hub2.context({{"thread_id", tid}, {"text", "继续"}});
            check(ctx["system"].get<std::string>().find("no_such") != std::string::npos, "failure readback in prompt");
            // roleplay action simulated (take book)
            json rp = hub2.chat({{"text", "扮演骑士，把手机拿起来"}, {"thread_id", tid}});
            check(jbool(rp, "roleplay", false), "roleplay auto-detected");
            check(rp["action_results"].size() == 1 && jbool(rp["action_results"][0], "simulated", false), "roleplay action simulated");
            json w = hub2.world();
            bool phone_held = false;
            for (const auto& o : w["objects"]) if (jstr(o, "id", "") == "phone" && jstr(o, "location", "") == "held") phone_held = true;
            check(!phone_held, "roleplay did not move phone");
            // sensitive memory write skipped
            json r3 = hub2.chat({{"text", "随便说点什么"}, {"thread_id", tid}});
            check(!r3["memory_skipped"].empty(), "sensitive memory skipped");
            bool skipped_sensitive = false;
            for (const auto& s : r3["memory_skipped"]) if (jstr(s, "reason", "") == "sensitive") skipped_sensitive = true;
            check(skipped_sensitive, "skipped reason sensitive");
            // fenced JSON
            json r4 = hub2.chat({{"text", "来点围栏"}, {"thread_id", tid}});
            check_eq(jstr(r4, "speech", ""), "围栏里的话", "fenced JSON parsed");
            check(!jbool(r4["provider"], "fallback", true), "no provider fallback");
            // plain text fallback
            json r5 = hub2.chat({{"text", "说点普通的"}, {"thread_id", tid}});
            check_eq(jstr(r5, "speech", ""), "这是纯文本降级。", "plain text fallback speech");
            bool has_plain = false;
            for (const auto& w : r5["warnings"]) if (w == "plain_text_fallback") has_plain = true;
            check(has_plain, "plain_text_fallback warning");
            // events: world_action count for 2 actions
            EventFilter wf;
            wf.thread_id = tid;
            wf.category = "world";
            check(hub2.events(wf)["count"].get<int>() >= 3, "world_action events emitted for each action");
            // external platform ingress is phone-gated: queued while the phone is on the desk
            json queued_ing = hub2.ingress("qq", {{"text", "外部消息"}, {"user_id", "bob"}, {"channel", "room1"}});
            check(jbool(queued_ing, "queued", false), "external ingress queues while phone not held");
            check(jstr(queued_ing, "speech", "").empty(), "queued external message does not trigger AI");
            json take_phone = hub2.world_act({{"intent", "take"}, {"target", "phone"}});
            check(jbool(take_phone, "ok", false), "take phone");
            check(take_phone["effects"].value("delivered", 0) >= 1, "take phone delivers queued external messages");
            // internal notes hidden from ingress and v1 (phone is held -> triggers immediately)
            json ing = hub2.ingress("wechat", {{"text", "你是谁"}, {"user_id", "alice"}, {"channel", "room1"}, {"auto_outbox", true}});
            check(jbool(ing, "ok", false), "ingress ok");
            check(!ing.contains("internal_notes"), "ingress hides internal_notes");
            check(ing["outbox"].size() == 1 && jstr(ing["outbox"][0], "status", "") == "pending", "ingress auto_outbox pending");
            check(ing["thread_id"].get<std::string>().find("thr_wechat_") == 0, "ingress deterministic thread id");
            json ing2 = hub2.ingress("wechat", {{"text", "继续聊"}, {"user_id", "alice"}, {"channel", "room1"}, {"auto_deliver", true}});
            check(ing2["thread_id"] == ing["thread_id"], "ingress thread continuity");
            bool auto_sent = false;
            for (const auto& o : ing2["outbox"]) if (jstr(o, "status", "") == "sent") auto_sent = true;
            check(auto_sent, "auto_deliver marks sent");
            OpenAIResult v1 = hub2.v1_chat({{"model", "galaxy-v0.1"}, {"messages", json::array({{{"role", "system"}, {"content", "调用方指令"}}, {{"role", "user"}, {"content", "你好"}}})}});
            check(v1.status == 200 && !v1.stream, "v1 non-stream");
            check(v1.body["choices"][0]["message"]["content"].is_string(), "v1 content");
            check(v1.body["galaxy"].contains("internal_notes_present") && !v1.body["galaxy"].contains("internal_notes"), "v1 hides internal_notes");
            check(v1.body["galaxy"]["provider"]["mode"] == "mock", "v1 provider meta");
            OpenAIResult v1s = hub2.v1_chat({{"model", "galaxy-v0.1"}, {"stream", true}, {"messages", json::array({{{"role", "user"}, {"content", "流式"}}})}});
            check(v1s.stream && v1s.sse.find("chat.completion.chunk") != std::string::npos && v1s.sse.find("[DONE]") != std::string::npos, "v1 SSE");
        });

        step("dsh prepare/observe idempotency + prompt", [&]() {
            std::string tid = "thr_dsh_selftest";
            json prep = hub.dsh_prepare({{"thread_id", tid}, {"text", "我叫小明，记住我喜欢绿茶"}, {"session_id", "s1"}, {"idempotency_key", "dsh:s1:1"}});
            check(jbool(prep, "ok", false), "dsh prepare ok");
            check(!jbool(prep, "reused", true), "first prepare not reused");
            check(prep["sections"].size() >= 8, "dsh sections");
            check(prep["system"].get<std::string>().find("Galaxy v0.1") != std::string::npos, "dsh system persona");
            check(prep["user_event_id"].is_string() && prep["prompt_event_id"].is_string(), "dsh event ids");
            int64_t events_after_first = hub.events(EventFilter{})["total"].get<int64_t>();
            json prep2 = hub.dsh_prepare({{"thread_id", tid}, {"text", "我叫小明，记住我喜欢绿茶"}, {"session_id", "s1"}, {"idempotency_key", "dsh:s1:1"}});
            check(jbool(prep2, "reused", false), "second prepare reused");
            check(prep2["user_event_id"] == prep["user_event_id"], "same user event id");
            check(prep2["prompt_event_id"] != prep["prompt_event_id"], "fresh prompt event on replay");
            int64_t events_after_second = hub.events(EventFilter{})["total"].get<int64_t>();
            check(events_after_second - events_after_first <= 3, "replay does not duplicate user/memory events");
            json obs = hub.dsh_observe({{"thread_id", tid}, {"text", "我是 Galaxy v0.1，记下了。"}, {"model", "dsh-model"}, {"provider", "dsh"}, {"session_id", "s1"}, {"idempotency_key", "dsh:s1:1:assistant"}});
            check(jbool(obs, "ok", false) && !jbool(obs, "reused", true), "dsh observe ok");
            check(!obs["self_state"]["did"].empty(), "dsh observe speech in self-state");
            json obs2 = hub.dsh_observe({{"thread_id", tid}, {"text", "我是 Galaxy v0.1，记下了。"}, {"idempotency_key", "dsh:s1:1:assistant"}});
            check(jbool(obs2, "reused", false), "dsh observe idempotent");
            EventFilter ef;
            ef.thread_id = tid;
            ef.topic = "assistant_message";
            check(hub.events(ef)["count"].get<int>() == 1, "one assistant event");
        });

        step("local worker heuristic jobs + consolidation + feedback + action idempotency", [&]() {
            json lw = hub.local_worker_status();
            check_eq(jstr(lw["status"], "mode", ""), "heuristic", "local worker heuristic mode");
            json l4 = hub.local_worker_run({{"kind", "l4"}, {"query", "我饿了"}});
            check(jbool(l4, "ok", false) && l4["result"]["worker"] == "heuristic", "l4 job heuristic");
            json ex = hub.local_worker_run({{"kind", "extract_memory"}, {"text", "记住蓝莓"}});
            check(ex["result"]["items"].size() == 1, "extract_memory heuristic item");
            json val = hub.local_worker_run({{"kind", "validate"}, {"parsed", {{"speech", ""}, {"actions", json::array()}}}});
            check(jbool(val["result"], "ok", true) == false, "validate catches empty speech");
            json sen = hub.local_worker_run({{"kind", "sensitive"}, {"text", "我的密码是 123456"}});
            check(jbool(sen["result"], "sensitive", false), "sensitive heuristic");
            json cons = hub.memory_consolidate({{"store", true}, {"limit", 10}});
            check(jbool(cons, "ok", false) && cons.contains("memory"), "consolidate stores memory");
            check_eq(jstr(cons["memory"], "kind", ""), "consolidation", "consolidation kind");
            json fb = hub.feedback({{"query", "q"}, {"output", "o"}, {"rating", 5}, {"text", "不错"},
                                    {"adjustments", json::array({{{"group", "expression"}, {"field", "warmth"}, {"value", 0.9}}})},
                                    {"relationship", {{"closeness", 0.8}, {"trust", 0.7}}}});
            check(jbool(fb, "ok", false) && fb["adjustments"].size() == 1, "feedback adjustments");
            check(fb["relationship"]["updated"].size() == 2, "feedback relationship updates");
            json a1 = hub.action_record({{"kind", "tool"}, {"intent", "search"}, {"idempotency_key", "tool-1"}});
            json a2 = hub.action_record({{"kind", "tool"}, {"intent", "search"}, {"idempotency_key", "tool-1"}});
            check(jbool(a2, "idempotent_replay", false) && a1["action"]["id"] == a2["action"]["id"], "action idempotency");
            json th = hub.create_thread({{"title", "线程A"}});
            json th2 = hub.create_thread({{"title", "线程B"}});
            json lk = hub.link_threads(th["thread"]["id"], {{"to_thread", th2["thread"]["id"]}, {"kind", "related"}});
            check(jbool(lk, "ok", false), "thread link");
            bool link_bad = false;
            try {
                hub.link_threads(th["thread"]["id"], {{"to_thread", "thr_missing"}});
            } catch (const ApiError& e) {
                link_bad = e.status == 400;
            }
            check(link_bad, "link nonexistent -> 400");
        });

        step("L4 memory gate: gradual opening, cue heat, low/high-power circuit, bindings, topic shift, preview read-only", [&]() {
            Config gc = cfg;
            gc.home = (tmp / "gate_home").string();
            gc.mock_script_path = "";
            gc.ensure_dirs();
            PersonHub gh(gc);
            auto t = gh.create_thread({{"title", "L4 门控测试"}});
            std::string tid = t["thread"]["id"];
            gh.memory_add({{"kind", "episode"}, {"gist", "用户小时候养过一条鱼"}, {"cues", json::array({"鱼", "小时候"})}, {"thread_id", tid}});
            gh.memory_add({{"kind", "episode"}, {"gist", "用户喜欢清淡的鱼"}, {"cues", json::array({"清淡", "鱼"})}, {"thread_id", tid}});
            auto g1 = gh.l4_gate_evaluate({{"thread_id", tid}, {"text", "今天有点累，随便聊聊"}});
            check(jbool(g1, "ok", false), "gate evaluate ok");
            check_eq(jstr(g1["state"], "circuit", ""), "low_power", "first turn low power");
            check(jnum(g1["state"], "openness", 0) < 0.45, "first turn gate only half open");
            check(g1["state"].value("l4_count", 0) == 0, "first turn no L4 binding");
            auto g2 = gh.l4_gate_evaluate({{"thread_id", tid}, {"text", "还是刚才那件事，我有点难过"}});
            check(jstr(g2["state"], "circuit", "") == "low_power", "second turn still low power (surface)");
            check(jnum(g2["state"], "persistence", 0) > jnum(g1["state"], "persistence", 0), "continuation raises persistence");
            check(jnum(g2["state"], "openness", 0) > jnum(g1["state"], "openness", 0), "gate opens gradually");
            check(g2["state"].value("l4_count", 0) == 0, "low power keeps L4 closed");
            check(!g2["state"]["active_cues"].empty(), "cue heat tracked");
            auto g3 = gh.l4_gate_evaluate({{"thread_id", tid}, {"text", "我真的记得小时候那条鱼，很重要"}});
            check(jstr(g3["state"], "circuit", "") == "high_power", "explicit recall + intensity + persistence -> high power");
            check(jnum(g3["state"], "openness", 0) > jnum(g2["state"], "openness", 0), "gate opens further");
            check(g3["state"].value("l4_count", 0) >= 1, "high power binds L4 memory");
            check(g3["state"].value("bound_total", 0) >= 1, "binding persisted");
            check(g3["state"].value("gate_size", 0) >= g2["state"].value("gate_size", 0), "gate capacity grows");
            auto g4 = gh.l4_gate_evaluate({{"thread_id", tid}, {"text", "继续说说那条鱼"}});
            check(jstr(g4["state"], "circuit", "") == "high_power", "continuation keeps high power");
            check(jnum(g4["state"], "persistence", 0) > jnum(g3["state"], "persistence", 0), "persistence keeps rising");
            check(g4["state"].value("l4_count", 0) >= 1, "L4 still bound");
            auto st = gh.l4_gate_get(tid);
            check(!st["bindings"].empty(), "gate state exposes bindings");
            auto g5 = gh.l4_gate_evaluate({{"thread_id", tid}, {"text", "今天天气怎么样"}});
            check(jstr(g5["state"], "circuit", "") == "low_power", "topic shift closes high-power circuit");
            check(jnum(g5["state"], "openness", 0) < jnum(g4["state"], "openness", 0), "topic shift lowers gate");
            check(jnum(g5["state"], "persistence", 0) < jnum(g4["state"], "persistence", 0), "topic shift resets persistence");
            check(g5["state"].value("l4_count", 0) == 0, "topic shift stops L4 binding");
            // Preview (context) must not mutate the real gate or bindings.
            double before_open = jnum(gh.l4_gate_get(tid)["state"], "openness", 0);
            auto ctx = gh.context({{"thread_id", tid}, {"text", "继续说说那条鱼"}});
            double after_open = jnum(gh.l4_gate_get(tid)["state"], "openness", 0);
            check_near(before_open, after_open, "context preview does not mutate gate");
            check(ctx.contains("l4_gate") && ctx["l4_gate"].is_object(), "context exposes l4_gate");
            check(ctx["system"].get<std::string>().find("记忆入口") != std::string::npos, "prompt has memory gate section");
            check(ctx["system"].get<std::string>().find("低功耗") != std::string::npos, "prompt explains low power surface");
            check(ctx["l4"].contains("tacit") && ctx["l4"]["tacit"].is_object(), "l4 exposes tacit imagery/feelings/associations");
            check(ctx["system"].get<std::string>().find("默契交互") != std::string::npos, "prompt explains tacit interaction");
            check(ctx["system"].get<std::string>().find("潜意识贴片") != std::string::npos, "prompt renders tacit block");
            check(ctx["l4"]["tacit"].value("associations", json::array()).size() >= 1, "tacit associations derive from memories/cues");
            // Low-power candidate is only a background influence (subconscious / care), never forced.
            auto lowc = gh.l4_gate_evaluate({{"thread_id", tid}, {"text", "嗯，随便聊聊吧"}});
            check(lowc["state"].value("l4_count", 0) == 0, "casual turn stays L4 closed");
            // Role mask: "不用扮演了" exits the short-term role and returns to normal talk.
            auto rt = gh.create_thread({{"title", "role exit"}});
            std::string rtid = rt["thread"]["id"];
            gh.set_role(rtid, {{"name", "骑士"}, {"detail", "守桥人"}});
            auto rexit = gh.chat({{"text", "好了，不用扮演了，恢复正常说话。"}, {"thread_id", rtid}});
            check(!jbool(rexit, "roleplay", true), "role exit turn is not roleplay");
            check(rexit["role"].is_null(), "role exit returns null role");
            check(!gh.thread_detail(rtid, 5)["active_role"].is_object(), "role exit clears active role");
            // Cook after putting fish into the pot (UI-reported flow) on a fresh world.
            auto cook_take = gh.world_act({{"intent", "take"}, {"target", "fridge_fish_01"}});
            check(jbool(cook_take, "ok", false), "take fish");
            auto cook_put = gh.world_act({{"intent", "put"}, {"target", "fridge_fish_01"}, {"params", {{"container", "pot"}}}});
            check(jbool(cook_put, "ok", false), "put fish into pot");
            auto cook_ok = gh.world_act({{"intent", "cook"}, {"target", "pot"}});
            check(jbool(cook_ok, "ok", false), "cook succeeds after fish put into pot");
            auto cook_again = gh.world_act({{"intent", "cook"}, {"target", "pot"}});
            check(!jbool(cook_again, "ok", true), "second cook fails while pot is already cooking");
            check(jstr(cook_again, "error", "").find("cooking") != std::string::npos, "already-cooking error");
            // "put back on desk" (surface placement) is accepted as move-to-location.
            auto take_book = gh.world_act({{"intent", "take"}, {"target", "book"}});
            check(jbool(take_book, "ok", false), "take book");
            auto put_desk = gh.world_act({{"intent", "put"}, {"target", "book"}, {"params", {{"container", "desk"}}}});
            check(jbool(put_desk, "ok", false), "put book on desk succeeds as surface placement");
            check(put_desk["effects"].value("location", "") == "desk", "book moves to desk");
            check(jstr(put_desk, "observation", "").find("书桌") != std::string::npos, "put-to-desk observation uses desk name");
            auto look_after = gh.world_act({{"intent", "look"}, {"target", "book"}});
            check(jbool(look_after, "ok", false), "look after put-to-desk");
        });

        step("storage: nested transactions use savepoints (inner rollback, nested commit, outer rollback)", [&]() {
            Database ndb((tmp / "nested_tx.db").string());
            ndb.exec("CREATE TABLE tx_probe(id INTEGER PRIMARY KEY AUTOINCREMENT, val TEXT)");
            ndb.transaction([&]() {
                ndb.exec("INSERT INTO tx_probe(val) VALUES('outer')");
                try {
                    ndb.transaction([&]() {
                        ndb.exec("INSERT INTO tx_probe(val) VALUES('inner_fail')");
                        throw std::runtime_error("inner boom");
                    });
                } catch (const std::runtime_error&) {
                    // inner failure is contained by its savepoint
                }
                ndb.exec("INSERT INTO tx_probe(val) VALUES('after_inner')");
            });
            check(ndb.scalar_int("SELECT COUNT(*) AS n FROM tx_probe") == 2, "inner rollback keeps outer rows");
            ndb.transaction([&]() {
                ndb.exec("INSERT INTO tx_probe(val) VALUES('outer2')");
                ndb.transaction([&]() { ndb.exec("INSERT INTO tx_probe(val) VALUES('inner_ok')"); });
            });
            check(ndb.scalar_int("SELECT COUNT(*) AS n FROM tx_probe") == 4, "nested commit persists");
            try {
                ndb.transaction([&]() {
                    ndb.exec("INSERT INTO tx_probe(val) VALUES('outer_fail')");
                    ndb.transaction([&]() { ndb.exec("INSERT INTO tx_probe(val) VALUES('inner_then_outer_fail')"); });
                    throw std::runtime_error("outer boom");
                });
            } catch (const std::runtime_error&) {
                // outer failure rolls back both outer rows and the inner savepoint
            }
            check(ndb.scalar_int("SELECT COUNT(*) AS n FROM tx_probe") == 4, "outer rollback reverts nested savepoint");
            check(!ndb.in_transaction(), "transaction depth reset after rollback");
        });

        step("layered world: surroundings, planner/continuity, clock, standby, reset, roleplay", [&]() {
            Config lc = cfg;
            lc.home = (tmp / "layered").string();
            lc.mock_script_path = "";
            lc.layered_mind = true;
            lc.weather_enabled = false;
            lc.clock_start = "2026-12-21 22:30";
            lc.standby_seed = 7;
            lc.standby_thunder_prob = 0.0;
            lc.standby_message_prob = 0.0;
            lc.standby_insomnia_prob = 0.0;
            lc.prompt_max_chars = 11000;
            PersonHub lh(lc);

            json env = lh.environment();
            check(jstr(env["time"], "now", "") == "2026-12-21 22:30", "clock_start seeds in-world clock");
            check(jstr(env["time"], "timezone", "").find("北京时间") != std::string::npos, "default timezone label");
            check(env["time"]["day"].get<int>() == 1, "day 1");
            check(!jbool(env["weather"], "enabled", true), "weather disabled in selftest");
            check(jstr(env["sleep"], "brief", "") == "还没睡过", "sleep brief initial");
            check(jstr(env["today"], "summary", "") == "还没做什么特别的事", "today summary initial");
            check(jstr(env["fixed"], "layout", "").find("玄关") != std::string::npos, "fixed home layout");
            json tools = lh.maintenance_tools();
            check(tools["count"].get<int>() == 28, "28 maintenance tools");
            check(jstr(tools, "note", "").find("待机循环") != std::string::npos, "tools note mentions standby loop");

            // 看手机: advances the clock by 5 min, updates phone screen/environment.
            json r = lh.maintenance_act({{"doing", "看手机"}});
            check(jbool(r, "ok", false) && !jbool(r, "blocked", true), "看手机 ok");
            check(jstr(r["time"], "now", "") == "2026-12-21 22:35", "看手机 advances 5 min");
            check(jstr(r, "world_update", "") == "手机屏幕：主屏；没有新消息。",
                  "phone main screen world_update (got '" + jstr(r, "world_update", "") + "')");
            check(jbool(r["environment"]["phone"], "held", false), "phone held after 看手机");

            // reset: clock/today/sleep reset; legacy held phone stays coherent (holding=phone).
            r = lh.maintenance_act({{"reset", true}});
            check(jbool(r, "ok", false), "reset ok");
            check(jstr(r["environment"]["time"], "now", "") == "2026-12-21 22:30", "reset re-seeds clock");
            check(jstr(r["environment"]["today"], "summary", "") == "还没做什么特别的事", "reset clears today");
            check(jbool(r["environment"]["phone"], "held", false), "reset keeps legacy phone held");
            check(jstr(r["environment"]["dynamic"]["body"], "holding", "") == "phone", "reset body holding coherent");

            // walk: street props registered; sleeping on the street is blocked with scene description, no time change.
            r = lh.maintenance_act({{"doing", "走在路上"}});
            check(jbool(r, "ok", false), "走在路上 ok");
            check(jstr(r["environment"]["position"], "scene", "") == "street", "on street");
            check(r["environment"]["props"].size() == 7, "7 street props registered");
            check(jstr(r["environment"]["position"], "location", "") == "road", "on the road");
            json before = lh.environment();
            r = lh.maintenance_act({{"doing", "睡觉"}});
            check(jbool(r, "blocked", false), "sleep on street blocked");
            check(jstr(r, "world_update", "").find("还在街上") != std::string::npos, "street sleep scene description");
            check(jstr(lh.environment()["time"], "now", "") == jstr(before["time"], "now", ""), "blocked keeps clock");
            check(jstr(lh.environment()["position"], "location", "") == "road", "blocked keeps position");

            // Put the phone down (it stayed held across resets), reset to 22:30, then
            // coherent prep (22:30+17=22:47); 睡觉 → standby to next 07:00 (493 min), day 2.
            check(jbool(lh.maintenance_act({{"doing", "放下手机"}}), "ok", false), "put phone down");
            check(jbool(lh.maintenance_act({{"reset", true}}), "ok", false), "reset before sleep");
            for (const char* d : {"换鞋", "洗脸", "刷牙", "去卧室"}) {
                r = lh.maintenance_act({{"doing", d}});
                check(jbool(r, "ok", false) && !jbool(r, "blocked", false), std::string("prep ") + d);
            }
            r = lh.maintenance_act({{"doing", "睡觉"}});
            check(jbool(r, "ok", false) && !jbool(r, "blocked", true), "sleep ok");
            json sl = r["sleep"];
            check(jstr(sl, "quality", "") == "morning" && !jbool(sl, "woke_early", true), "natural morning wake");
            check(jstr(sl, "from", "") == "2026-12-21 22:47" && jstr(sl, "to", "") == "2026-12-22 07:00",
                  "standby window 22:47→07:00");
            check(sl["sleep_minutes"].get<int>() == 493, "sleep minutes 493");
            check(jstr(sl, "awake_reason", "") == "morning", "awake_reason morning");
            check(sl["events"].empty(), "no early wake events with zero probabilities");
            env = lh.environment();
            check(jstr(env["time"], "now", "") == "2026-12-22 07:00" && env["time"]["day"].get<int>() == 2,
                  "clock advanced to day 2 07:00");
            check(jstr(env["dynamic"]["body"], "awake_reason", "") == "morning" &&
                      !jbool(env["dynamic"]["body"], "in_bed", true), "morning awake out of bed");
            check(jstr(env["sleep"], "brief", "").find("昨夜 22:47 睡下，07:00 自然醒") != std::string::npos,
                  "sleep brief records last night");
            check(env["today"]["counts"]["sleeps"].get<int>() == 1, "today counts.sleeps == 1");
            // standby_loop event recorded in the recent event stream.
            json st_now = lh.state();
            bool has_standby = false;
            for (const auto& e : st_now["recent_events"]) {
                if (jstr(e, "topic", "") == "standby_loop") has_standby = true;
            }
            check(has_standby, "standby_loop event emitted");

            // Prompt: dedicated surroundings section (time/weather/sleep/today) + layered contract.
            json ctx = lh.context({{"text", "现在几点了"}, {"layered", true}});
            std::string sys = jstr(ctx, "system", "");
            check(sys.find("【当前时间】2026-12-22 07:00（周二，早上；第 2 天；北京时间（UTC+08:00））") != std::string::npos,
                  "prompt current time after wake");
            check(sys.find("【今日天气】天气同步已关闭。") != std::string::npos, "prompt weather disabled note");
            check(sys.find("【睡眠】昨夜 22:47 睡下，07:00 自然醒。") != std::string::npos, "prompt sleep record");
            check(sys.find("## 周围环境（固定位置 + 动态变化）") != std::string::npos, "prompt surroundings section");
            check(sys.find("## 分层输出契约") != std::string::npos, "prompt layered contract");
            check(sys.find("不要调用工具——你没有工具") != std::string::npos, "layered contract no-tools rule");

            // Roleplay is simulation only: env/time/body unchanged; results simulated; no standby run.
            json snap = lh.environment();
            json rp = lh.maintenance_act({{"doing", "走在路上"}, {"roleplay", true}});
            check(jbool(rp["maintenance"], "simulated", false), "roleplay maintenance simulated");
            for (const auto& a : rp["actions"]) check(jbool(a, "simulated", false), "roleplay action simulated");
            json after = lh.environment();
            check(jstr(after["position"], "location", "") == jstr(snap["position"], "location", ""), "roleplay keeps position");
            check(jstr(after["time"], "now", "") == jstr(snap["time"], "now", ""), "roleplay keeps clock");
            check(after["props"].size() == snap["props"].size(), "roleplay keeps props");
            check(jstr(after["dynamic"]["body"], "holding", "") == jstr(snap["dynamic"]["body"], "holding", ""),
                  "roleplay keeps body");

            // Explicit time control: set next day 08:15 (周二/早上/第 3 天), then advance 20 min.
            json tm = lh.maintenance_time({{"set", "2026-12-23 08:15"}});
            check(jbool(tm, "ok", false), "maintenance_time set ok");
            check(jstr(tm["time"], "now", "") == "2026-12-23 08:15" && jstr(tm["time"], "weekday", "") == "周三",
                  "set clock weekday");
            check(tm["time"]["day"].get<int>() == 3 && jstr(tm["time"], "period", "") == "早上", "set clock day/period");
            tm = lh.maintenance_time({{"advance_minutes", 20}});
            check(jstr(tm["time"], "now", "") == "2026-12-23 08:35", "advance_minutes 20");
        });

        step("budget enforcement via hub context", [&]() {
            Config cfg3 = cfg;
            cfg3.prompt_max_chars = 900;
            cfg3.mock_script_path = "";
            PersonHub small(cfg3);
            for (int i = 0; i < 6; ++i) {
                small.memory_add({{"kind", "episode"}, {"gist", "这是一条很长的记忆用于预算测试 " + std::to_string(i) + std::string(120, 'x')}});
            }
            json ctx = small.context({{"text", "预算测试"}, {"thread_id", ""}});
            check(ctx["chars"].get<int>() <= 900, "context chars <= 900 (got " + std::to_string(ctx["chars"].get<int>()) + ")");
            bool warn = false;
            for (const auto& w : ctx["warnings"]) if (w == "prompt_truncated") warn = true;
            check(warn, "prompt_truncated warning");
        });

        std::cout << "Selftest finished: " << (failures == 0 ? "ALL PASSED" : std::to_string(failures) + " FAILED") << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Selftest fatal: " << e.what() << "\n";
        failures++;
    }
    std::error_code ec;
    fs::remove_all(tmp, ec);
    return failures == 0 ? 0 : 1;
}

}  // namespace galaxy
