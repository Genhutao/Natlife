#pragma once

#include "db.hpp"
#include "util.hpp"

#include <optional>
#include <string>
#include <vector>

namespace galaxy {

std::vector<std::string> extract_cues(const std::string& text,
                                      const std::vector<std::string>& provided = {},
                                      int limit = 16);
bool looks_roleplay(const std::string& text);
// Explicit "stop acting / back to normal" phrases (e.g. 不用扮演了/退出角色/做回你自己).
bool looks_role_exit(const std::string& text);
std::string event_category(const std::string& topic);

struct ThreadRegistry {
    Database& db;
    explicit ThreadRegistry(Database& d) : db(d) {}

    std::optional<json> ensure(const std::string& thread_id = "", const std::string& kind = "conversation",
                               const std::string& title = "", const json& tags = json::array(),
                               const std::string& privacy = "personal", bool create = true);
    std::optional<json> get(const std::string& thread_id);
    std::vector<json> list(int limit = 50);
    void touch(const std::string& thread_id, const std::optional<std::string>& summary = std::nullopt,
               const std::optional<std::string>& title = std::nullopt);
    json link(const std::string& from_thread, const std::string& to_thread, const std::string& kind,
              const json& evidence, double confidence);
    std::vector<json> links(const std::string& thread_id = "");
    json set_role(const std::string& thread_id, const json& role);
    json clear_role(const std::string& thread_id);
    std::optional<json> active_role(const std::string& thread_id);
    json row_to_json(const json& row);
};

struct EventInput {
    std::string topic;
    std::string producer = "hub";
    std::string thread_id;
    json payload = json::object();
    std::vector<std::string> cues;
    bool roleplay = false;
    std::vector<std::string> evidence;
    double confidence = 1.0;
    std::string parent_event_id;
    std::string correlation_id;
    std::string causal_id;
    std::string priority = "normal";
    std::optional<json> target;
    std::string idempotency_key;
    std::string failure_policy = "retry";
    std::string occurred_at;
    std::string known_at;
    std::string status = "new";
};

struct EventFilter {
    std::string thread_id;
    std::string topic;
    std::string category;
    std::string q;
    int limit = 100;
    std::optional<int64_t> before_seq;
};

struct EventLog {
    Database& db;
    explicit EventLog(Database& d) : db(d) {}

    json append(const EventInput& in);
    std::optional<json> get(const std::string& id);
    std::optional<json> get_by_idempotency(const std::string& key);
    std::vector<json> list(const EventFilter& f);
    int64_t count(const EventFilter& f);
    std::vector<json> thread_events(const std::string& thread_id, int limit = 100);
    void update(const std::string& id, const std::optional<std::string>& status = std::nullopt,
                const json* payload = nullptr);
    json cues(const std::string& thread_id = "", const std::string& q = "", int limit = 50);
    json row_to_json(const json& row);
};

}  // namespace galaxy
