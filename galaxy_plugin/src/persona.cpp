#include "persona.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace galaxy {

namespace {

const std::vector<std::string>& groups() {
    static const std::vector<std::string> g = {"core", "temperament", "attachment", "defense",
                                               "social", "cognitive", "expression", "drives", "plasticity"};
    return g;
}

bool in_groups(const std::string& g) {
    return std::find(groups().begin(), groups().end(), g) != groups().end();
}

const std::set<std::string>& attachment_styles() {
    static const std::set<std::string> s = {"secure", "avoidant", "anxious", "disorganized", "mixed"};
    return s;
}

const std::set<std::string>& defenses() {
    static const std::set<std::string> s = {"reaction_formation", "rationalization", "projection",
                                            "displacement", "repression"};
    return s;
}

bool numeric_range(const std::string& group, const std::string& field, double& lo, double& hi) {
    if (group == "temperament") {
        if (field == "mood") { lo = -1.0; hi = 1.0; return true; }
        if (field == "arousal" || field == "threat_sensitivity" || field == "novelty_seeking" ||
            field == "impulse_control" || field == "recovery_speed") {
            lo = 0.0; hi = 1.0; return true;
        }
        return false;
    }
    if (group == "attachment") {
        if (field == "closeness_need" || field == "abandonment_sensitivity" || field == "trust_default") {
            lo = 0.0; hi = 1.0; return true;
        }
        return false;
    }
    if (group == "defense") {
        if (field == "rigidity") { lo = 0.0; hi = 1.0; return true; }
        return false;
    }
    if (group == "social") {
        if (field == "warmth" || field == "dominance" || field == "conformity" || field == "shame" || field == "guilt") {
            lo = 0.0; hi = 1.0; return true;
        }
        return false;
    }
    if (group == "cognitive") {
        if (field == "abstraction" || field == "rumination" || field == "ambiguity_tolerance" || field == "source_confidence") {
            lo = 0.0; hi = 1.0; return true;
        }
        return false;
    }
    if (group == "expression") {
        if (field == "directness" || field == "verbosity" || field == "humor" || field == "warmth" || field == "profanity") {
            lo = 0.0; hi = 1.0; return true;
        }
        return false;
    }
    if (group == "drives") {
        if (field == "sex" || field == "touch" || field == "aggression" || field == "care" || field == "play" ||
            field == "rest" || field == "exploration" || field == "dominance" || field == "curiosity") {
            lo = 0.0; hi = 1.0; return true;
        }
        return false;
    }
    if (group == "plasticity") {
        if (field == "core" || field == "temperament" || field == "expression") {
            lo = 0.0; hi = 1.0; return true;
        }
        return false;
    }
    return false;
}

std::vector<std::string> to_string_list(const json& value, size_t max_items, size_t max_chars) {
    std::vector<std::string> out;
    auto push = [&](const std::string& raw) {
        std::string s = trim(raw);
        if (!s.empty() && out.size() < max_items) out.push_back(utf8_truncate(s, max_chars));
    };
    if (value.is_string()) {
        std::string s = value.get<std::string>();
        for (char& c : s) {
            if (c == '；' || c == '，') c = ',';
        }
        for (const auto& part : split(s, ',')) push(part);
        // also split on ';'
        if (out.size() == 1 && s.find(';') != std::string::npos) {
            out.clear();
            for (const auto& part : split(s, ';')) push(part);
        }
    } else if (value.is_array()) {
        for (const auto& x : value) {
            if (x.is_string()) push(x.get<std::string>());
            else if (x.is_number() || x.is_boolean()) push(jstr(json{{"v", x}}, "v"));
        }
    } else {
        throw std::invalid_argument("expected a string or list of strings");
    }
    return out;
}

std::string role_id_from_evidence(const json& evidence) {
    if (!evidence.is_array()) return "";
    for (const auto& x : evidence) {
        if (x.is_string()) {
            std::string s = x.get<std::string>();
            if (starts_with(s, "role:")) return s.substr(5);
        }
    }
    return "";
}

json row_to_role(const json& row) {
    json d = row;
    d["role"] = jload(jstr(d, "role_json", "{}"), json::object());
    d.erase("role_json");
    d["evidence"] = jload(jstr(d, "evidence_json", "[]"), json::array());
    d.erase("evidence_json");
    return d;
}

}  // namespace

json default_persona() {
    return json{
        {"core", {{"identity", "Galaxy v0.1"},
                  {"values", {"谨慎", "务实", "有温度", "先核验", "尊重用户边界", "不虚构执行"}},
                  {"boundaries", {"不冒充他人", "不替用户做未授权的外部动作", "不把角色当成现实", "不虚构执行或记忆"}}}},
        {"temperament", {{"mood", 0.0}, {"arousal", 0.4}, {"threat_sensitivity", 0.5}, {"novelty_seeking", 0.5},
                         {"impulse_control", 0.5}, {"recovery_speed", 0.5}}},
        {"attachment", {{"style", "secure"}, {"closeness_need", 0.5}, {"abandonment_sensitivity", 0.5},
                        {"trust_default", 0.5}}},
        {"defense", {{"preferred", json::array()}, {"thresholds", json::object()}, {"rigidity", 0.5},
                     {"available", {"reaction_formation", "rationalization", "projection", "displacement", "repression"}}}},
        {"social", {{"warmth", 0.5}, {"dominance", 0.5}, {"conformity", 0.5}, {"shame", 0.5}, {"guilt", 0.5}}},
        {"cognitive", {{"abstraction", 0.5}, {"rumination", 0.5}, {"ambiguity_tolerance", 0.5}, {"source_confidence", 0.5}}},
        {"expression", {{"directness", 0.5}, {"verbosity", 0.5}, {"humor", 0.5}, {"warmth", 0.5}, {"profanity", 0.0}}},
        {"drives", {{"sex", 0.5}, {"touch", 0.5}, {"aggression", 0.5}, {"care", 0.5}, {"play", 0.5}, {"rest", 0.5},
                    {"exploration", 0.5}, {"dominance", 0.5}, {"curiosity", 0.5}}},
        {"plasticity", {{"core", 0.1}, {"temperament", 0.3}, {"expression", 0.8}}},
    };
}

std::string canonical_digest(const json& groups) { return sha256_hex(jdump(groups)); }

json PersonaStore::coerce_value(const std::string& group, const std::string& field, const json& value) {
    if (group == "core") {
        if (field == "identity") {
            if (!value.is_string() || trim(value.get<std::string>()).empty()) {
                throw std::invalid_argument("core.identity must be a non-empty string");
            }
            return utf8_truncate(trim(value.get<std::string>()), 80);
        }
        if (field == "values" || field == "boundaries") {
            if (!value.is_string() && !value.is_array()) {
                throw std::invalid_argument("core." + field + " must be a list of strings");
            }
            auto items = to_string_list(value, 24, 80);
            return json(items);
        }
        throw std::invalid_argument("unknown core field: " + field);
    }
    if (!in_groups(group)) throw std::invalid_argument("unknown persona group: " + group);
    json def = default_persona();
    if (!def[group].contains(field)) throw std::invalid_argument("unknown field " + group + "." + field);

    if (group == "attachment" && field == "style") {
        if (!value.is_string()) throw std::invalid_argument("attachment.style must be a string");
        std::string style = to_lower_ascii(trim(value.get<std::string>()));
        if (!attachment_styles().count(style)) throw std::invalid_argument("attachment.style is not allowed");
        return style;
    }
    if (group == "defense" && field == "preferred") {
        std::vector<std::string> out;
        auto add = [&](const std::string& raw) {
            std::string s = trim(raw);
            if (defenses().count(s) && std::find(out.begin(), out.end(), s) == out.end() && out.size() < 5) out.push_back(s);
        };
        if (value.is_array()) {
            for (const auto& x : value) if (x.is_string()) add(x.get<std::string>());
        } else if (value.is_string()) {
            add(value.get<std::string>());
        } else {
            throw std::invalid_argument("defense.preferred must be a list");
        }
        return json(out);
    }
    if (group == "defense" && field == "thresholds") {
        if (!value.is_object()) throw std::invalid_argument("defense.thresholds must be an object");
        json out = json::object();
        for (auto& [k, v] : value.items()) {
            if (!defenses().count(k)) continue;
            double d = 0.0;
            if (v.is_number()) d = v.get<double>();
            else if (v.is_string()) {
                try { d = std::stod(v.get<std::string>()); } catch (...) { continue; }
            } else continue;
            out[k] = d;
        }
        return out;
    }
    if (group == "defense" && field == "available") {
        return def["defense"]["available"];
    }
    double lo = 0.0, hi = 1.0;
    if (numeric_range(group, field, lo, hi)) {
        double d = 0.0;
        if (value.is_number()) d = value.get<double>();
        else if (value.is_string()) {
            try { d = std::stod(trim(value.get<std::string>())); }
            catch (...) { throw std::invalid_argument(group + "." + field + " must be numeric"); }
        } else if (value.is_boolean()) d = value.get<bool>() ? 1.0 : 0.0;
        else throw std::invalid_argument(group + "." + field + " must be numeric");
        return round4(clampd(d, lo, hi));
    }
    throw std::invalid_argument("unknown field " + group + "." + field);
}

void PersonaStore::ensure_default() {
    auto row = db.one("SELECT id FROM persona_profile WHERE id='personal'");
    if (row) return;
    json groups = default_persona();
    db.exec("INSERT INTO persona_profile(id,version,digest,updated_at,updated_by,groups_json,evidence_json) "
            "VALUES('personal',1,?,?,?,?,?)",
            json::array({canonical_digest(groups), now_iso(), "system", jdump(groups), "[]"}));
}

json PersonaStore::get() {
    auto row = db.one("SELECT * FROM persona_profile WHERE id='personal'");
    if (!row) throw std::runtime_error("persona profile missing");
    json groups = jload(jstr(*row, "groups_json", "{}"), default_persona());
    if (!groups.is_object()) groups = default_persona();
    return json{{"id", jstr(*row, "id", "personal")},
                {"version", jint(*row, "version", 1)},
                {"digest", jstr(*row, "digest", "")},
                {"updated_at", jstr(*row, "updated_at", "")},
                {"updated_by", jstr(*row, "updated_by", "")},
                {"groups", groups},
                {"evidence", jload(jstr(*row, "evidence_json", "[]"), json::array())}};
}

json PersonaStore::projection(const json& role) {
    json profile = get();
    json g = profile["groups"];
    json proj = {
        {"identity", g["core"]["identity"]},
        {"values", g["core"]["values"]},
        {"boundaries", g["core"]["boundaries"]},
        {"temperament", g["temperament"]},
        {"attachment", g["attachment"]},
        {"social", g["social"]},
        {"cognitive", g["cognitive"]},
        {"expression", g["expression"]},
        {"drives", g["drives"]},
        {"defense", {{"preferred", g["defense"]["preferred"]}, {"rigidity", g["defense"]["rigidity"]}}},
    };
    if (role.is_object() && !jstr(role, "name", "").empty()) {
        proj["active_role"] = {{"name", jstr(role, "name", "")},
                               {"detail", jstr(role, "detail", "")},
                               {"cue", jstr(role, "cue", "")},
                               {"note", "short-term role mask; core values/boundaries still apply"}};
    }
    return proj;
}

json PersonaStore::history(int limit) {
    if (limit <= 0) limit = 50;
    if (limit > 500) limit = 500;
    auto rows = db.query("SELECT * FROM persona_history ORDER BY id DESC LIMIT ?", json::array({limit}));
    json out = json::array();
    for (const auto& r : rows) {
        json d = r;
        d["old_value"] = jload(jstr(d, "old_value_json", "null"), json(nullptr));
        d.erase("old_value_json");
        d["new_value"] = jload(jstr(d, "new_value_json", "null"), json(nullptr));
        d.erase("new_value_json");
        d["evidence"] = jload(jstr(d, "evidence_json", "[]"), json::array());
        d.erase("evidence_json");
        d["snapshot"] = jload(jstr(d, "snapshot_json", "{}"), json::object());
        d.erase("snapshot_json");
        d["group"] = jstr(d, "group_name", "");
        d.erase("group_name");
        out.push_back(d);
    }
    return out;
}

json PersonaStore::proposals(const std::string& status, int limit) {
    if (limit <= 0) limit = 50;
    if (limit > 500) limit = 500;
    std::vector<json> rows;
    if (status.empty() || status == "all") {
        rows = db.query("SELECT * FROM persona_proposals ORDER BY created_at DESC, rowid DESC LIMIT ?", json::array({limit}));
    } else {
        rows = db.query("SELECT * FROM persona_proposals WHERE status=? ORDER BY created_at DESC, rowid DESC LIMIT ?",
                        json::array({status, limit}));
    }
    json out = json::array();
    for (const auto& r : rows) {
        json d = r;
        d["old_value"] = jload(jstr(d, "old_value_json", "null"), json(nullptr));
        d.erase("old_value_json");
        d["new_value"] = jload(jstr(d, "new_value_json", "null"), json(nullptr));
        d.erase("new_value_json");
        d["evidence"] = jload(jstr(d, "evidence_json", "[]"), json::array());
        d.erase("evidence_json");
        d["group"] = jstr(d, "group_name", "");
        d.erase("group_name");
        out.push_back(d);
    }
    return out;
}

json PersonaStore::record_change(const json& old_groups, const json& new_groups, const std::string& group,
                                 const std::string& field, const std::string& mode, const std::string& reason,
                                 const std::vector<std::string>& evidence, const std::string& thread_id,
                                 const std::string& actor, const json& old_value, const json& new_value) {
    int version = get().value("version", 1) + 1;
    std::string now = now_iso();
    std::string digest = canonical_digest(new_groups);
    json evidence_json = json(evidence);
    db.transaction([&]() {
        db.exec("UPDATE persona_profile SET version=?, digest=?, updated_at=?, updated_by=?, groups_json=?, evidence_json=? WHERE id='personal'",
                json::array({version, digest, now, actor, jdump(new_groups), jdump(evidence_json)}));
        db.exec("INSERT INTO persona_history(version,changed_at,changed_by,group_name,field,old_value_json,new_value_json,reason,evidence_json,mode,snapshot_json,thread_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                json::array({version, now, actor, group, field, jdump(old_value), jdump(new_value), utf8_truncate(reason, 500),
                             jdump(evidence_json), mode, jdump(old_groups), thread_id.empty() ? json(nullptr) : json(thread_id)}));
        return 0;
    });
    return json{{"ok", true}, {"version", version}, {"digest", digest}, {"group", group}, {"field", field},
                {"old", old_value}, {"new", new_value}, {"mode", mode}, {"applied", true}, {"needs_confirmation", false}};
}

json PersonaStore::propose(const std::string& group, const std::string& field, const json& value,
                           const std::string& mode, const std::string& reason,
                           const std::vector<std::string>& evidence, const std::string& thread_id) {
    if (!in_groups(group)) throw std::invalid_argument("unknown persona group: " + group);
    json coerced = coerce_value(group, field, value);
    json profile = get();
    json old = profile["groups"][group].contains(field) ? profile["groups"][group][field] : json(nullptr);
    std::string pid = new_id("prop");
    std::string now = now_iso();
    db.exec("INSERT INTO persona_proposals(id,group_name,field,old_value_json,new_value_json,reason,evidence_json,mode,thread_id,status,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            json::array({pid, group, field, jdump(old), jdump(coerced), utf8_truncate(reason, 500), jdump(json(evidence)),
                         mode, thread_id.empty() ? json(nullptr) : json(thread_id), "pending", now}));
    json proposal = {{"id", pid}, {"group", group}, {"field", field}, {"old_value", old}, {"new_value", coerced},
                     {"reason", reason}, {"evidence", evidence}, {"mode", mode},
                     {"thread_id", thread_id.empty() ? json(nullptr) : json(thread_id)},
                     {"status", "pending"}, {"created_at", now}, {"resolved_at", nullptr}};
    return json{{"ok", true}, {"needs_confirmation", true}, {"proposal_id", pid}, {"group", group},
                {"field", field}, {"old", old}, {"new", coerced}, {"proposal", proposal}};
}

json PersonaStore::confirm(const std::string& proposal_id, bool approved, const std::string& actor) {
    auto row = db.one("SELECT * FROM persona_proposals WHERE id=?", json::array({proposal_id}));
    if (!row) throw std::invalid_argument("proposal not found");
    if (jstr(*row, "status", "") != "pending") {
        return json{{"ok", false}, {"error", "proposal already " + jstr(*row, "status", "")}, {"proposal_id", proposal_id},
                    {"status", jstr(*row, "status", "")}};
    }
    std::string now = now_iso();
    std::string group = jstr(*row, "group_name", "");
    std::string field = jstr(*row, "field", "");
    std::string mode = jstr(*row, "mode", "user_edit");
    std::string reason = jstr(*row, "reason", "");
    json evidence = jload(jstr(*row, "evidence_json", "[]"), json::array());
    std::string thread_id = jstr(*row, "thread_id", "");
    std::string role_id = role_id_from_evidence(evidence);

    if (!approved) {
        db.exec("UPDATE persona_proposals SET status='rejected', resolved_at=? WHERE id=?", json::array({now, proposal_id}));
        if (!role_id.empty()) {
            db.exec("UPDATE persistent_roles SET status='rejected' WHERE id=? AND status='pending'", json::array({role_id}));
        }
        return json{{"ok", true}, {"approved", false}, {"proposal_id", proposal_id}, {"status", "rejected"}};
    }

    json value = jload(jstr(*row, "new_value_json", "null"), json(nullptr));
    json profile = get();
    json old_groups = profile["groups"];
    json old_value = old_groups[group].contains(field) ? old_groups[group][field] : json(nullptr);
    json new_groups = old_groups;
    new_groups[group][field] = value;
    json result = record_change(old_groups, new_groups, group, field, mode, reason,
                                evidence.get<std::vector<std::string>>(), thread_id, actor, old_value, value);
    db.exec("UPDATE persona_proposals SET status='approved', resolved_at=? WHERE id=?", json::array({now, proposal_id}));
    result["approved"] = true;
    result["proposal_id"] = proposal_id;
    result["needs_confirmation"] = false;
    if (mode == "long_term_role" && !role_id.empty()) {
        db.exec("UPDATE persistent_roles SET status='active' WHERE id=?", json::array({role_id}));
        auto rr = db.one("SELECT * FROM persistent_roles WHERE id=?", json::array({role_id}));
        if (rr) result["persistent_role"] = row_to_role(*rr);
    }
    return result;
}

json PersonaStore::update(const std::string& group, const std::string& field, const json& value,
                          const std::string& mode, const std::string& reason,
                          const std::vector<std::string>& evidence, bool confirmed,
                          const std::string& thread_id, const std::string& actor) {
    if (!in_groups(group)) throw std::invalid_argument("unknown persona group: " + group);
    json coerced = coerce_value(group, field, value);
    json profile = get();
    json old_groups = profile["groups"];
    json old_value = old_groups[group].contains(field) ? old_groups[group][field] : json(nullptr);
    if (group == "core" && !confirmed) {
        return propose(group, field, coerced, mode, reason, evidence, thread_id);
    }
    if (old_value.is_number() && !old_value.is_boolean() &&
        (mode == "feedback" || mode == "reflection" || mode == "relationship" || mode == "long_term_role")) {
        std::string rate_key = group == "core" ? "core" : (group == "expression" ? "expression" : "temperament");
        double rate = 0.3;
        if (old_groups["plasticity"].contains(rate_key) && old_groups["plasticity"][rate_key].is_number()) {
            rate = old_groups["plasticity"][rate_key].get<double>();
        }
        double old_num = old_value.get<double>();
        double new_num = old_num + (coerced.get<double>() - old_num) * rate;
        coerced = round4(new_num);
    }
    json new_groups = old_groups;
    new_groups[group][field] = coerced;
    return record_change(old_groups, new_groups, group, field, mode, reason, evidence, thread_id, actor, old_value, coerced);
}

json PersonaStore::update_relationship(const std::string& person, const json& closeness, const json& trust,
                                       const json& abandonment_sensitivity, const std::string& thread_id,
                                       const std::string& reason, const std::vector<std::string>& evidence,
                                       bool confirmed) {
    json updated = json::array();
    struct Field {
        const char* name;
        const json* value;
    };
    Field fields[] = {{"closeness_need", &closeness}, {"trust_default", &trust},
                      {"abandonment_sensitivity", &abandonment_sensitivity}};
    std::vector<std::string> ev = evidence;
    ev.push_back("person:" + (person.empty() ? std::string("user") : person));
    for (const auto& f : fields) {
        if (f.value->is_null()) continue;
        json r = update("attachment", f.name, *f.value, "relationship", reason, ev, confirmed, thread_id, "relationship");
        updated.push_back(r);
    }
    return json{{"ok", true}, {"updated", updated}, {"person", person.empty() ? "user" : person}};
}

json PersonaStore::promote_role(const json& role, const std::string& thread_id, const std::string& reason,
                                bool confirmed, const std::vector<std::string>& evidence) {
    std::string name = trim(jstr(role, "name", ""));
    if (name.empty()) throw std::invalid_argument("role name is required for promotion");
    std::string detail = utf8_truncate(trim(jstr(role, "detail", "")), 150);
    std::string cue = utf8_truncate(trim(jstr(role, "cue", "")), 100);
    std::string rid = new_id("role");
    std::string now = now_iso();
    std::vector<std::string> ev = evidence;
    ev.push_back("thread:" + thread_id);
    db.exec("INSERT INTO persistent_roles(id,role_json,thread_id,promoted_at,evidence_json,status,version,source) "
            "VALUES(?,?,?,?,?,?,?,?)",
            json::array({rid, jdump(json{{"name", name}, {"detail", detail}, {"cue", cue}}),
                         thread_id.empty() ? json(nullptr) : json(thread_id), now, jdump(json(ev)),
                         confirmed ? "active" : "pending", 1, "user_promote"}));
    json persistent = {{"id", rid}, {"name", name}, {"detail", detail}, {"cue", cue},
                       {"status", confirmed ? "active" : "pending"}, {"thread_id", thread_id.empty() ? json(nullptr) : json(thread_id)}};
    if (!confirmed) {
        std::vector<std::string> pev = ev;
        pev.push_back("role:" + rid);
        json proposal = propose("core", "identity", name, "long_term_role",
                                reason.empty() ? "promote long-term role" : reason, pev, thread_id);
        return json{{"ok", true}, {"needs_confirmation", true}, {"role_id", rid},
                    {"persistent_role", persistent}, {"proposal", proposal}};
    }
    std::vector<std::string> pev = ev;
    pev.push_back("role:" + rid);
    json result = update("core", "identity", name, "long_term_role",
                         reason.empty() ? "promote long-term role" : reason, pev, true, thread_id, "role_promote");
    db.exec("UPDATE persistent_roles SET status='active' WHERE id=?", json::array({rid}));
    return json{{"ok", true}, {"needs_confirmation", false}, {"role_id", rid},
                {"persistent_role", persistent}, {"persona", result}};
}

json PersonaStore::persistent_roles(bool active_only) {
    std::string sql = "SELECT * FROM persistent_roles";
    if (active_only) sql += " WHERE status='active'";
    sql += " ORDER BY promoted_at DESC, rowid DESC";
    auto rows = db.query(sql);
    json out = json::array();
    for (const auto& r : rows) out.push_back(row_to_role(r));
    return out;
}

json PersonaStore::rollback(int version, const std::string& actor, const std::string& reason) {
    auto row = db.one("SELECT * FROM persona_history WHERE version=?", json::array({version}));
    if (!row) throw std::invalid_argument("version " + std::to_string(version) + " not found in persona history");
    json snapshot = jload(jstr(*row, "snapshot_json", "{}"), json::object());
    if (!snapshot.is_object() || snapshot.empty()) throw std::invalid_argument("snapshot missing");
    json current = get();
    std::string now = now_iso();
    int new_version = current.value("version", 1) + 1;
    std::string digest = canonical_digest(snapshot);
    db.transaction([&]() {
        db.exec("UPDATE persona_profile SET version=?, digest=?, updated_at=?, updated_by=?, groups_json=?, evidence_json=? WHERE id='personal'",
                json::array({new_version, digest, now, actor, jdump(snapshot), jdump(json::array({"rollback:" + std::to_string(version)}))}));
        db.exec("INSERT INTO persona_history(version,changed_at,changed_by,group_name,field,old_value_json,new_value_json,reason,evidence_json,mode,snapshot_json,thread_id) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                json::array({new_version, now, actor, "all", "rollback", jdump(current["groups"]), jdump(snapshot), reason,
                             jdump(json::array({"rollback:" + std::to_string(version)})), "rollback", jdump(current["groups"]), nullptr}));
        return 0;
    });
    int roles_updated = 0;
    std::string restored_identity = snapshot.value("core", json::object()).value("identity", "");
    auto roles = db.query("SELECT * FROM persistent_roles");
    for (const auto& r : roles) {
        json role = jload(jstr(r, "role_json", "{}"), json::object());
        std::string name = jstr(role, "name", "");
        std::string status = jstr(r, "status", "");
        std::string desired = status;
        if (name == restored_identity && (status == "active" || status == "rolled_back")) desired = "active";
        else if (name != restored_identity && status == "active") desired = "rolled_back";
        if (desired != status) {
            db.exec("UPDATE persistent_roles SET status=? WHERE id=?", json::array({desired, jstr(r, "id", "")}));
            ++roles_updated;
        }
    }
    return json{{"ok", true}, {"version", new_version}, {"digest", digest}, {"restored_from", version},
                {"roles_updated", roles_updated}};
}

}  // namespace galaxy
