#include "world.hpp"

#include <algorithm>
#include <stdexcept>

namespace galaxy {

namespace {

const std::string DEFAULT_SCENE = "room";

std::string lower_trim(const std::string& s) { return to_lower_ascii(trim(s)); }

}  // namespace

WorldStore::WorldStore(Database& d) : db(d) { ensure_defaults(); }

void WorldStore::ensure_defaults() {
    if (db.one("SELECT id FROM world_scenes WHERE id=?", json::array({DEFAULT_SCENE}))) return;
    std::string now = now_iso();
    struct Obj {
        const char* id;
        const char* type;
        const char* name;
        const char* loc;
        json state;
        const char* vis;
    };
    std::vector<Obj> objs = {
        {"pot", "object", "锅", "kitchen", {{"clean", true}, {"contents", json::array()}}, "visible"},
        {"book", "object", "书", "desk", {{"open", false}}, "visible"},
        {"phone", "object", "手机", "desk", {{"unread", 0}, {"screen", "home"}}, "visible"},
        {"desk", "furniture", "书桌", "room", json::object(), "visible"},
        {"bed", "furniture", "床", "bedroom", {{"made", true}}, "visible"},
        {"fridge_fish_01", "food", "鱼", "fridge", {{"fresh", true}}, "visible"},
    };
    struct Cont {
        const char* id;
        const char* loc;
        const char* name;
        int cap;
        json inv;
    };
    std::vector<Cont> conts = {
        {"fridge", "kitchen", "冰箱", 10, json::array({"fridge_fish_01"})},
        {"pot", "kitchen", "锅", 3, json::array()},
    };
    db.transaction([&]() {
        db.exec("INSERT INTO world_scenes(id,name,description,version,created_at) VALUES(?,?,?,?,?)",
                json::array({DEFAULT_SCENE, "房间", "卧室、书桌与厨房一角", 1, now}));
        for (const auto& o : objs) {
            db.exec("INSERT INTO world_objects(id,type,name,scene_id,location,state_json,lifecycle,visibility,provisional,version,created_at,updated_at) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                    json::array({o.id, o.type, o.name, DEFAULT_SCENE, o.loc, jdump(o.state), "active", o.vis, 0, 1, now, now}));
        }
        for (const auto& c : conts) {
            db.exec("INSERT INTO world_containers(id,scene_id,location,capacity,inventory_json,version,updated_at) VALUES(?,?,?,?,?,?,?)",
                    json::array({c.id, DEFAULT_SCENE, c.loc, c.cap, jdump(c.inv), 1, now}));
        }
        return 0;
    });
}

json WorldStore::row_to_object(const json& row) {
    json d = row;
    d["state"] = jload(jstr(d, "state_json", "{}"), json::object());
    d.erase("state_json");
    d["provisional"] = jbool(d, "provisional", false);
    d["tombstone"] = jbool(d, "tombstone", false);
    return d;
}

json WorldStore::row_to_container(const json& row) {
    json d = row;
    d["inventory"] = jload(jstr(d, "inventory_json", "[]"), json::array());
    d.erase("inventory_json");
    return d;
}

std::optional<json> WorldStore::get_object(const std::string& oid) {
    auto row = db.one("SELECT * FROM world_objects WHERE id=?", json::array({oid}));
    if (!row) return std::nullopt;
    return row_to_object(*row);
}

std::optional<json> WorldStore::get_container(const std::string& cid) {
    auto row = db.one("SELECT * FROM world_containers WHERE id=?", json::array({cid}));
    if (!row) return std::nullopt;
    return row_to_container(*row);
}

json WorldStore::look(const std::string& scene_id, bool include_history) {
    auto scene = db.one("SELECT * FROM world_scenes WHERE id=?", json::array({scene_id}));
    auto obj_rows = db.query("SELECT * FROM world_objects WHERE scene_id=? AND tombstone=0 ORDER BY id", json::array({scene_id}));
    auto cont_rows = db.query("SELECT * FROM world_containers WHERE scene_id=? ORDER BY id", json::array({scene_id}));
    json objects = json::array();
    for (const auto& r : obj_rows) objects.push_back(row_to_object(r));
    json containers = json::array();
    for (const auto& r : cont_rows) containers.push_back(row_to_container(r));
    json result = {{"scene", scene ? *scene : json(nullptr)}, {"objects", objects}, {"containers", containers}};
    if (include_history) {
        auto obs_rows = db.query("SELECT * FROM world_observations WHERE scene_id=? ORDER BY rowid DESC LIMIT 10", json::array({scene_id}));
        std::reverse(obs_rows.begin(), obs_rows.end());
        json obs = json::array();
        for (auto& r : obs_rows) {
            r["noticed"] = jbool(r, "noticed", true);
            obs.push_back(r);
        }
        result["observations"] = obs;
    }
    auto tick_rows = db.query("SELECT * FROM world_ticks ORDER BY rowid DESC LIMIT 20");
    std::reverse(tick_rows.begin(), tick_rows.end());
    json ticks = json::array();
    for (auto& r : tick_rows) {
        r["effects"] = jload(jstr(r, "effects_json", "[]"), json::array());
        r.erase("effects_json");
        ticks.push_back(r);
    }
    result["ticks"] = ticks;
    return result;
}

json WorldStore::observe(const std::string& text, const std::string& thread_id, const std::string& source,
                         double salience, bool noticed, const std::string& scene_id) {
    std::string oid = new_id("obs");
    db.exec("INSERT INTO world_observations(id,scene_id,text,source,salience,noticed,thread_id,evidence_json,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            json::array({oid, scene_id, utf8_truncate(text, 500), source, salience, noticed ? 1 : 0,
                         thread_id.empty() ? json(nullptr) : json(thread_id), "[]", now_iso()}));
    return json{{"id", oid}, {"text", text}, {"source", source}, {"noticed", noticed}};
}

WorldStore::Validation WorldStore::validate_action(const std::string& raw_intent, const std::string& raw_target,
                                                   const json& raw_params) {
    Validation v;
    std::string intent = lower_trim(raw_intent);
    std::string target = trim(raw_target);
    json params = raw_params.is_object() ? raw_params : json::object();
    if (intent == "look" || intent == "rest" || intent == "clean") {
        v.ok = true;
        v.clean = {{"intent", intent}, {"target", target}, {"params", params}};
        return v;
    }
    if (intent == "phone_look") {
        auto phone = get_object("phone");
        if (!phone) {
            v.error = "phone not found";
            return v;
        }
        if (phone->value("location", "") != "held") {
            v.error = "phone is not held; take the phone first";
            return v;
        }
        v.ok = true;
        v.clean = {{"intent", "phone_look"}, {"target", "phone"}};
        return v;
    }
    if (intent == "take" || intent == "pick") {
        auto obj = get_object(target);
        if (!obj || obj->value("lifecycle", "") != "active") {
            v.error = "object not found: " + target;
            return v;
        }
        if (obj->value("location", "") == "held") {
            v.error = "object already held: " + target;
            return v;
        }
        v.ok = true;
        v.clean = {{"intent", "take"}, {"target", target}};
        return v;
    }
    if (intent == "put" || intent == "place") {
        auto obj = get_object(target);
        if (!obj || obj->value("lifecycle", "") != "active") {
            v.error = "object not found: " + target;
            return v;
        }
        if (obj->value("location", "") != "held") {
            v.error = "object is not held: " + target;
            return v;
        }
        std::string cid = jstr(params, "container", jstr(params, "to", ""));
        if (cid.empty()) cid = trim(jstr(params, "container", ""));
        auto cont = get_container(cid);
        if (!cont) {
            // "把书放回书桌/放床上" is a surface placement, not a container: treat
            // put/place onto a known location as move-to-location.
            for (const char* loc : {"desk", "bed", "room", "kitchen", "bedroom", "table", "floor", "sofa", "chair"}) {
                if (cid == loc) {
                    v.ok = true;
                    v.clean = {{"intent", "move"}, {"target", target}, {"location", cid}, {"from_put", true}};
                    return v;
                }
            }
            v.error = "container not found: " + cid;
            return v;
        }
        auto inv = cont->value("inventory", json::array());
        if (!inv.is_array()) inv = json::array();
        if (std::find(inv.begin(), inv.end(), target) != inv.end()) {
            v.error = "container already has object: " + target;
            return v;
        }
        int cap = cont->value("capacity", 20);
        if (static_cast<int>(inv.size()) >= cap) {
            v.error = "container is full: " + cid;
            return v;
        }
        v.ok = true;
        v.clean = {{"intent", "put"}, {"target", target}, {"container", cid}};
        return v;
    }
    if (intent == "move") {
        auto obj = get_object(target);
        if (!obj || obj->value("lifecycle", "") != "active") {
            v.error = "object not found: " + target;
            return v;
        }
        std::string loc = jstr(params, "to", jstr(params, "location", ""));
        if (loc.empty()) {
            v.error = "move requires params.to";
            return v;
        }
        v.ok = true;
        v.clean = {{"intent", "move"}, {"target", target}, {"location", loc}};
        return v;
    }
    if (intent == "use" || intent == "cook") {
        auto pot = get_object("pot");
        auto fish = get_object("fridge_fish_01");
        auto fridge = get_container("fridge");
        auto potc = get_container("pot");
        if (!pot || !fish || !fridge) {
            v.error = "kitchen objects missing";
            return v;
        }
        auto inv = fridge->value("inventory", json::array());
        if (!inv.is_array()) inv = json::array();
        auto pstate = pot->value("state", json::object());
        if (!pstate.is_object()) pstate = json::object();
        bool cooking = pstate.value("cooking", false);
        if (cooking) {
            v.error = "pot is already cooking (fish already in pot)";
            return v;
        }
        bool fish_in_fridge = fish->value("location", "") == "fridge" &&
                              std::find(inv.begin(), inv.end(), "fridge_fish_01") != inv.end();
        bool fish_in_pot = fish->value("location", "") == "pot";
        if (!fish_in_pot && potc) {
            auto pinv = potc->value("inventory", json::array());
            if (pinv.is_array() && std::find(pinv.begin(), pinv.end(), "fridge_fish_01") != pinv.end()) fish_in_pot = true;
        }
        if (pstate.contains("contents") && pstate["contents"].is_array()) {
            for (const auto& x : pstate["contents"]) if (x == "fish") fish_in_pot = true;
        }
        if (!fish_in_fridge && !fish_in_pot) {
            if (fish->value("location", "") == "held") v.error = "fish is held; put it into the pot first";
            else v.error = "no fish in fridge or pot (negative inventory)";
            return v;
        }
        v.ok = true;
        v.clean = {{"intent", "cook"}, {"target", "pot"}, {"fish", "fridge_fish_01"},
                   {"source", fish_in_fridge ? "fridge" : "pot"}};
        return v;
    }
    if (intent == "read") {
        if (!get_object("book")) {
            v.error = "book not found";
            return v;
        }
        v.ok = true;
        v.clean = {{"intent", "read"}, {"target", "book"}};
        return v;
    }
    if (intent == "phone_reply") {
        auto phone = get_object("phone");
        if (!phone) {
            v.error = "phone not found";
            return v;
        }
        std::string text = trim(jstr(params, "content", jstr(params, "text", "")));
        if (text.empty()) {
            v.error = "phone_reply requires content";
            return v;
        }
        if (phone->value("location", "") != "held") {
            v.error = "phone is not held; take the phone first";
            return v;
        }
        v.ok = true;
        v.clean = {{"intent", "phone_reply"}, {"target", "phone"}, {"content", text}};
        return v;
    }
    v.error = "unknown intent: " + intent;
    return v;
}

json WorldStore::execute(const std::string& raw_intent, const std::string& raw_target, const json& raw_params,
                         const std::string& thread_id, const std::string& actor, bool roleplay) {
    (void)actor;
    std::string intent = lower_trim(raw_intent);
    std::string target = trim(raw_target);
    json params = raw_params.is_object() ? raw_params : json::object();
    Validation v = validate_action(intent, target, params);
    if (roleplay) {
        return json{{"ok", true}, {"status", "executed"}, {"simulated", true}, {"roleplay", true},
                    {"intent", intent}, {"target", target}, {"effects", {{"roleplay", true}}},
                    {"message", "角色剧情中的动作，仅模拟，不改变现实世界"}};
    }
    if (!v.ok) {
        return json{{"ok", false}, {"status", "failed"}, {"intent", intent}, {"target", target},
                    {"error", v.error}, {"effects", json::object()}};
    }
    // put/place onto a surface was normalized to a move by validate_action.
    if (jstr(v.clean, "intent", "") == "move" && (intent == "put" || intent == "place")) intent = "move";
    std::string now = now_iso();
    json effects = json::object();
    std::string observation;
    db.transaction([&]() {
        if (intent == "take" || intent == "pick") {
            auto conts = db.query("SELECT * FROM world_containers");
            for (const auto& c : conts) {
                json inv = jload(jstr(c, "inventory_json", "[]"), json::array());
                if (!inv.is_array()) inv = json::array();
                auto it = std::find(inv.begin(), inv.end(), target);
                if (it != inv.end()) {
                    inv.erase(it);
                    db.exec("UPDATE world_containers SET inventory_json=?, version=version+1, updated_at=? WHERE id=?",
                            json::array({jdump(inv), now, jstr(c, "id", "")}));
                }
            }
            if (target == "fridge_fish_01") {
                auto pot = get_object("pot");
                if (pot) {
                    json state = pot->value("state", json::object());
                    if (!state.is_object()) state = json::object();
                    state["contents"] = json::array();
                    state["cooking"] = false;
                    db.exec("UPDATE world_objects SET state_json=?, version=version+1, updated_at=? WHERE id='pot'",
                            json::array({jdump(state), now}));
                }
            }
            db.exec("UPDATE world_objects SET location='held', version=version+1, updated_at=? WHERE id=?", json::array({now, target}));
            effects = {{"location", "held"}};
            auto obj = get_object(target);
            observation = "拿起了" + (obj ? obj->value("name", target) : target);
        } else if (intent == "put" || intent == "place") {
            std::string cid = jstr(v.clean, "container", "");
            auto cont = get_container(cid);
            json inv = cont ? cont->value("inventory", json::array()) : json::array();
            if (!inv.is_array()) inv = json::array();
            inv.push_back(target);
            db.exec("UPDATE world_containers SET inventory_json=?, version=version+1, updated_at=? WHERE id=?",
                    json::array({jdump(inv), now, cid}));
            db.exec("UPDATE world_objects SET location=?, version=version+1, updated_at=? WHERE id=?",
                    json::array({cid, now, target}));
            if (cid == "pot" && target == "fridge_fish_01") {
                auto pot = get_object("pot");
                if (pot) {
                    json state = pot->value("state", json::object());
                    if (!state.is_object()) state = json::object();
                    state["contents"] = json::array({"fish"});
                    state["cooking"] = false;
                    db.exec("UPDATE world_objects SET state_json=?, version=version+1, updated_at=? WHERE id='pot'",
                            json::array({jdump(state), now}));
                }
            }
            effects = {{"container", cid}, {"inventory", inv}};
            auto obj = get_object(target);
            // Localized container label for the human-facing observation (ids stay
            // in effects/params for machine consumers).
            std::string cname = cid == "pot" ? "锅" : (cid == "fridge" ? "冰箱" : cid);
            observation = "把" + (obj ? obj->value("name", target) : target) + "放进了" + cname;
        } else if (intent == "move") {
            std::string loc = jstr(v.clean, "location", "");
            db.exec("UPDATE world_objects SET location=?, version=version+1, updated_at=? WHERE id=?",
                    json::array({loc, now, target}));
            effects = {{"location", loc}};
            if (jbool(v.clean, "from_put", false)) effects["from_put"] = true;
            auto obj = get_object(target);
            auto locobj = get_object(loc);
            std::string objname = obj ? obj->value("name", target) : target;
            std::string locname = locobj ? locobj->value("name", loc) : loc;
            observation = "把" + objname + (jbool(v.clean, "from_put", false) ? "放到了" : "移到了") + locname;
        } else if (intent == "use" || intent == "cook") {
            auto fridge = get_container("fridge");
            json inv = fridge ? fridge->value("inventory", json::array()) : json::array();
            if (!inv.is_array()) inv = json::array();
            json new_inv = json::array();
            for (const auto& x : inv) if (x != "fridge_fish_01") new_inv.push_back(x);
            if (new_inv.size() != inv.size()) {
                db.exec("UPDATE world_containers SET inventory_json=?, version=version+1, updated_at=? WHERE id='fridge'",
                        json::array({jdump(new_inv), now}));
            }
            auto potc = get_container("pot");
            json pinv = potc ? potc->value("inventory", json::array()) : json::array();
            if (!pinv.is_array()) pinv = json::array();
            auto pot = get_object("pot");
            json state = pot ? pot->value("state", json::object()) : json::object();
            if (!state.is_object()) state = json::object();
            state["clean"] = false;
            state["contents"] = json::array({"fish"});
            state["cooking"] = true;
            db.exec("UPDATE world_objects SET state_json=?, version=version+1, updated_at=? WHERE id='pot'",
                    json::array({jdump(state), now}));
            db.exec("UPDATE world_objects SET location='pot', version=version+1, updated_at=? WHERE id='fridge_fish_01'",
                    json::array({now}));
            effects = {{"fish_location", "pot"}, {"pot_dirty", true}, {"cooking", true},
                       {"fridge_inventory", new_inv}, {"pot_inventory", pinv}};
            if (jstr(v.clean, "source", "fridge") == "fridge") effects["removed_from_fridge"] = "fridge_fish_01";
            else effects["from_pot"] = true;
            observation = "锅里炖上了鱼，厨房飘出香味";
        } else if (intent == "look") {
            // Looking around makes previously unnoticed external observations
            // part of the AI's noticed world (perception gating).
            int unnoted = static_cast<int>(db.scalar_int("SELECT COUNT(*) AS n FROM world_observations WHERE scene_id='room' AND noticed=0"));
            db.exec("UPDATE world_observations SET noticed=1 WHERE scene_id='room' AND noticed=0");
            effects = {{"looked", true}, {"noticed_observations", unnoted}};
            observation = unnoted > 0 ? "环顾四周，注意到了之前没留意的动静" : "环顾四周，房间里一切如常";
        } else if (intent == "clean") {
            auto pot = get_object("pot");
            json state = pot ? pot->value("state", json::object()) : json::object();
            if (!state.is_object()) state = json::object();
            state["clean"] = true;
            state["cooking"] = false;
            db.exec("UPDATE world_objects SET state_json=?, version=version+1, updated_at=? WHERE id='pot'",
                    json::array({jdump(state), now}));
            effects = {{"pot_clean", true}};
            observation = "把锅和厨房收拾干净了";
        } else if (intent == "read") {
            auto book = get_object("book");
            json state = book ? book->value("state", json::object()) : json::object();
            if (!state.is_object()) state = json::object();
            state["open"] = true;
            state["last_read"] = now;
            db.exec("UPDATE world_objects SET state_json=?, version=version+1, updated_at=? WHERE id='book'",
                    json::array({jdump(state), now}));
            effects = {{"book_open", true}};
            observation = "翻开书读了一会儿";
        } else if (intent == "rest") {
            auto bed = get_object("bed");
            json state = bed ? bed->value("state", json::object()) : json::object();
            if (!state.is_object()) state = json::object();
            state["made"] = false;
            state["rested"] = true;
            db.exec("UPDATE world_objects SET state_json=?, version=version+1, updated_at=? WHERE id='bed'",
                    json::array({jdump(state), now}));
            effects = {{"rested", true}};
            observation = "躺下休息了一会儿";
        } else if (intent == "phone_look") {
            auto phone = get_object("phone");
            json state = phone ? phone->value("state", json::object()) : json::object();
            if (!state.is_object()) state = json::object();
            state["screen"] = "on";
            db.exec("UPDATE world_objects SET state_json=?, version=version+1, updated_at=? WHERE id='phone'",
                    json::array({jdump(state), now}));
            effects = {{"unread", state.value("unread", 0)}};
            observation = "拿起手机，有 " + std::to_string(state.value("unread", 0)) + " 条未读";
        } else if (intent == "phone_reply") {
            auto phone = get_object("phone");
            json state = phone ? phone->value("state", json::object()) : json::object();
            if (!state.is_object()) state = json::object();
            std::string content = jstr(v.clean, "content", "");
            state["last_reply"] = content;
            state["screen"] = "chat";
            db.exec("UPDATE world_objects SET state_json=?, version=version+1, updated_at=? WHERE id='phone'",
                    json::array({jdump(state), now}));
            effects = {{"reply_queued", true}, {"content", content}};
            observation = "在手机上回复：" + utf8_truncate(content, 60);
        }
        return 0;
    });
    if (!observation.empty()) {
        observe(observation, thread_id, "world_executed", 0.6, true);
    }
    return json{{"ok", true}, {"status", "executed"}, {"intent", intent}, {"target", target},
                {"effects", effects}, {"observation", observation}};
}

// ---------------------------------------------------------------------------
// Outbox
// ---------------------------------------------------------------------------

json Outbox::row_to_json(const json& row) {
    json d = row;
    d["target"] = jload(jstr(d, "target_json", "{}"), json::object());
    d.erase("target_json");
    d["evidence"] = jload(jstr(d, "evidence_json", "[]"), json::array());
    d.erase("evidence_json");
    d["receipt"] = jload(jstr(d, "receipt_json", "{}"), json::object());
    d.erase("receipt_json");
    return d;
}

json Outbox::enqueue(const json& target, const std::string& raw_content, const std::string& kind,
                     const std::string& thread_id, const std::string& idempotency_key,
                     const std::vector<std::string>& evidence) {
    std::string content = trim(raw_content);
    if (content.empty()) throw std::invalid_argument("outbox content is required");
    if (!target.is_object() || jstr(target, "channel", "").empty()) {
        throw std::invalid_argument("outbox target.channel is required");
    }
    if (!idempotency_key.empty()) {
        auto existing = db.one("SELECT * FROM outbox WHERE idempotency_key=?", json::array({idempotency_key}));
        if (existing) {
            json out = row_to_json(*existing);
            out["idempotent_replay"] = true;
            return out;
        }
    }
    std::string oid = new_id("out");
    db.exec("INSERT INTO outbox(id,thread_id,target_json,kind,content,status,idempotency_key,evidence_json,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            json::array({oid, thread_id.empty() ? json(nullptr) : json(thread_id), jdump(target),
                         kind.empty() ? "reply" : kind, utf8_truncate(content, 4000), "pending",
                         idempotency_key.empty() ? json(nullptr) : json(idempotency_key),
                         jdump(json(evidence)), now_iso()}));
    return get(oid).value_or(json::object());
}

std::optional<json> Outbox::get(const std::string& id) {
    auto row = db.one("SELECT * FROM outbox WHERE id=?", json::array({id}));
    if (!row) return std::nullopt;
    return row_to_json(*row);
}

std::vector<json> Outbox::list(const std::string& status, int limit, const std::string& thread_id) {
    if (limit <= 0) limit = 50;
    if (limit > 500) limit = 500;
    std::string sql = "SELECT * FROM outbox WHERE 1=1";
    json params = json::array();
    if (!status.empty()) {
        sql += " AND status=?";
        params.push_back(status);
    }
    if (!thread_id.empty()) {
        sql += " AND thread_id=?";
        params.push_back(thread_id);
    }
    sql += " ORDER BY rowid DESC LIMIT ?";
    params.push_back(limit);
    auto rows = db.query(sql, params);
    std::vector<json> out;
    for (const auto& r : rows) out.push_back(row_to_json(r));
    return out;
}

json Outbox::stats() {
    auto rows = db.query("SELECT status, COUNT(*) AS n FROM outbox GROUP BY status");
    json out = {{"pending", 0}, {"sent", 0}, {"failed", 0}, {"dead", 0}};
    for (const auto& r : rows) out[jstr(r, "status", "")] = r.value("n", 0);
    return out;
}

json Outbox::deliver(const std::string& id, bool success, const json& receipt, const std::string& error,
                     const std::string& actor) {
    (void)actor;
    auto row = db.one("SELECT * FROM outbox WHERE id=?", json::array({id}));
    if (!row) throw std::invalid_argument("outbox item not found");
    if (jstr(*row, "status", "") == "sent" || jstr(*row, "status", "") == "dead") {
        json out = row_to_json(*row);
        out["already_final"] = true;
        return out;
    }
    std::string now = now_iso();
    int retry = static_cast<int>(jint(*row, "retry_count", 0)) + (success ? 0 : 1);
    // Five failed deliveries move the item to the dead-letter state; it then
    // behaves as final (like sent) so adapters stop retrying.
    std::string status = success ? "sent" : (retry >= 5 ? "dead" : "failed");
    db.exec("UPDATE outbox SET status=?, sent_at=?, receipt_json=?, retry_count=?, error=? WHERE id=?",
            json::array({status, success ? json(now) : json(nullptr), jdump(receipt), retry,
                         error.empty() ? json(nullptr) : json(error), id}));
    return get(id).value_or(json::object());
}

// ---------------------------------------------------------------------------
// ActionLedger
// ---------------------------------------------------------------------------

json ActionLedger::row_to_json(const json& row) {
    json d = row;
    d["params"] = jload(jstr(d, "params_json", "{}"), json::object());
    d.erase("params_json");
    d["result"] = jload(jstr(d, "result_json", "{}"), json::object());
    d.erase("result_json");
    d["effect"] = jload(jstr(d, "effect_json", "{}"), json::object());
    d.erase("effect_json");
    d["evidence"] = jload(jstr(d, "evidence_json", "[]"), json::array());
    d.erase("evidence_json");
    d["roleplay"] = jbool(d, "roleplay", false);
    return d;
}

json ActionLedger::record(const std::string& kind, const std::string& intent, const std::string& target,
                          const json& params, const std::string& status, const json& result, const json& effect,
                          const std::string& thread_id, const std::string& actor, bool roleplay,
                          const std::vector<std::string>& evidence, const std::string& idempotency_key,
                          const std::string& error, const std::string& created_at, const std::string& executed_at) {
    if (!idempotency_key.empty()) {
        auto existing = db.one("SELECT * FROM actions WHERE idempotency_key=?", json::array({idempotency_key}));
        if (existing) {
            json out = row_to_json(*existing);
            out["idempotent_replay"] = true;
            return out;
        }
    }
    std::string aid = new_id("act");
    std::string now = now_iso();
    std::string created = created_at.empty() ? now : created_at;
    std::string executed = executed_at;
    if (executed.empty() && status == "executed") executed = now;
    db.exec("INSERT INTO actions(id,idempotency_key,thread_id,actor,kind,intent,target,params_json,status,result_json,effect_json,evidence_json,roleplay,created_at,executed_at,error) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            json::array({aid, idempotency_key.empty() ? json(nullptr) : json(idempotency_key),
                         thread_id.empty() ? json(nullptr) : json(thread_id), actor.empty() ? "Galaxy v0.1" : actor,
                         kind.empty() ? "action" : kind, intent, target.empty() ? json(nullptr) : json(target),
                         jdump(params.is_object() ? params : json::object()), status,
                         jdump(result.is_object() ? result : json::object()),
                         jdump(effect.is_object() ? effect : json::object()), jdump(json(evidence)),
                         roleplay ? 1 : 0, created, executed.empty() ? json(nullptr) : json(executed),
                         error.empty() ? json(nullptr) : json(error)}));
    return get(aid).value_or(json::object());
}

std::optional<json> ActionLedger::get(const std::string& id) {
    auto row = db.one("SELECT * FROM actions WHERE id=?", json::array({id}));
    if (!row) return std::nullopt;
    return row_to_json(*row);
}

std::vector<json> ActionLedger::list(const std::string& thread_id, int limit) {
    if (limit <= 0) limit = 50;
    if (limit > 500) limit = 500;
    std::vector<json> rows;
    if (!thread_id.empty()) {
        rows = db.query("SELECT * FROM actions WHERE thread_id=? ORDER BY rowid DESC LIMIT ?", json::array({thread_id, limit}));
    } else {
        rows = db.query("SELECT * FROM actions ORDER BY rowid DESC LIMIT ?", json::array({limit}));
    }
    std::vector<json> out;
    for (const auto& r : rows) out.push_back(row_to_json(r));
    return out;
}

json ActionLedger::self_state(const std::string& thread_id, int limit) {
    if (limit <= 0) limit = 8;
    if (limit > 50) limit = 50;
    std::vector<json> rows;
    if (!thread_id.empty()) {
        rows = db.query("SELECT * FROM actions WHERE thread_id=? ORDER BY rowid DESC LIMIT ?", json::array({thread_id, limit * 2}));
    } else {
        rows = db.query("SELECT * FROM actions ORDER BY rowid DESC LIMIT ?", json::array({limit * 2}));
    }
    std::vector<json> recent;
    for (const auto& r : rows) recent.push_back(row_to_json(r));
    json pending = json::array();
    json failed = json::array();
    for (const auto& r : recent) {
        std::string st = r.value("status", "");
        if (st == "proposed" || st == "validated" || st == "pending") pending.push_back(r);
        if (st == "failed" || st == "rejected") failed.push_back(r);
    }
    Outbox outbox(db);
    json pending_outbox = json::array();
    for (const auto& item : outbox.list("pending", 6, thread_id)) pending_outbox.push_back(item);
    json did = json::array();
    for (size_t i = 0; i < recent.size() && static_cast<int>(i) < limit; ++i) {
        const auto& r = recent[i];
        std::string label = r.value("intent", "");
        if (label.empty()) label = r.value("kind", "");
        std::string target = r.value("target", json(nullptr)).is_null() ? "" : r.value("target", "");
        if (!target.empty()) label += ":" + target;
        if (r.value("kind", "") == "speech") {
            std::string text = r.contains("result") && r["result"].is_object() ? jstr(r["result"], "text", "") : "";
            label = text.empty() ? "说了一句话" : ("说：" + utf8_truncate(text, 80));
        }
        did.push_back({{"action_id", r.value("id", "")}, {"kind", r.value("kind", "")}, {"intent", r.value("intent", "")},
                       {"target", r.value("target", json(nullptr))}, {"status", r.value("status", "")},
                       {"label", label}, {"result", r.value("result", json::object())},
                       {"effect", r.value("effect", json::object())}, {"roleplay", r.value("roleplay", false)},
                       {"created_at", r.value("created_at", "")}});
    }
    std::vector<std::string> labels;
    for (size_t i = 0; i < did.size() && i < 4; ++i) labels.push_back(did[i].value("label", ""));
    return json{{"did", did}, {"pending", pending}, {"failed", failed}, {"pending_outbox", pending_outbox},
                {"summary", labels.empty() ? "还没有动作" : join(labels, "；")}};
}

}  // namespace galaxy
