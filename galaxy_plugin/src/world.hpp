#pragma once

#include "db.hpp"
#include "util.hpp"

#include <optional>
#include <string>
#include <vector>

namespace galaxy {

class WorldStore {
public:
    explicit WorldStore(Database& d);
    json look(const std::string& scene_id = "room", bool include_history = true);
    std::optional<json> get_object(const std::string& oid);
    std::optional<json> get_container(const std::string& cid);
    json observe(const std::string& text, const std::string& thread_id = "", const std::string& source = "user_said",
                 double salience = 0.5, bool noticed = true, const std::string& scene_id = "room");
    json execute(const std::string& intent, const std::string& target = "", const json& params = json::object(),
                 const std::string& thread_id = "", const std::string& actor = "Galaxy v0.1", bool roleplay = false);

private:
    Database& db;
    void ensure_defaults();
    json row_to_object(const json& row);
    json row_to_container(const json& row);
    struct Validation {
        bool ok = false;
        std::string error;
        json clean = json::object();
    };
    Validation validate_action(const std::string& intent, const std::string& target, const json& params);
};

class Outbox {
public:
    explicit Outbox(Database& d) : db(d) {}
    json enqueue(const json& target, const std::string& content, const std::string& kind = "reply",
                 const std::string& thread_id = "", const std::string& idempotency_key = "",
                 const std::vector<std::string>& evidence = {});
    std::optional<json> get(const std::string& id);
    std::vector<json> list(const std::string& status = "", int limit = 50, const std::string& thread_id = "");
    json stats();
    json deliver(const std::string& id, bool success = true, const json& receipt = json::object(),
                 const std::string& error = "", const std::string& actor = "channel");
    json row_to_json(const json& row);

private:
    Database& db;
};

class ActionLedger {
public:
    explicit ActionLedger(Database& d) : db(d) {}
    json record(const std::string& kind, const std::string& intent = "", const std::string& target = "",
                const json& params = json::object(), const std::string& status = "executed",
                const json& result = json::object(), const json& effect = json::object(),
                const std::string& thread_id = "", const std::string& actor = "Galaxy v0.1",
                bool roleplay = false, const std::vector<std::string>& evidence = {},
                const std::string& idempotency_key = "", const std::string& error = "",
                const std::string& created_at = "", const std::string& executed_at = "");
    std::optional<json> get(const std::string& id);
    std::vector<json> list(const std::string& thread_id = "", int limit = 50);
    json self_state(const std::string& thread_id = "", int limit = 8);
    json row_to_json(const json& row);

private:
    Database& db;
};

}  // namespace galaxy
