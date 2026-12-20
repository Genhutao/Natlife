#pragma once

#include "db.hpp"
#include "events.hpp"
#include "util.hpp"

#include <optional>
#include <string>
#include <vector>

namespace galaxy {

bool is_sensitive_text(const std::string& text);
std::vector<json> extract_memories(const std::string& text, bool roleplay = false);

class MemoryStore {
public:
    explicit MemoryStore(Database& d) : db(d) {}

    json remember(const std::string& kind, const std::string& gist, const std::string& detail = "",
                  const std::vector<std::string>& cues = {}, const std::string& thread_id = "",
                  const std::string& source = "user_said", const std::string& epistemic = "user_said",
                  bool roleplay = false, const json& metadata = json::object(),
                  const std::string& valid_from = "", const std::string& valid_to = "");
    std::optional<json> get(const std::string& id);
    std::optional<json> find_duplicate(const std::string& gist, const std::string& thread_id, bool roleplay = false);
    std::vector<json> list(const std::string& thread_id = "", bool include_deleted = false, int limit = 100,
                           const std::string& kind = "");
    json search(const std::string& query, const std::vector<std::string>& cues = {},
                const std::string& thread_id = "", int limit = 5, bool allow_roleplay = false,
                bool allow_cross_thread = false, double min_score = 0.12);
    json forget(const std::string& id, const std::string& reason = "user_forget");
    json correct(const std::string& id, const std::optional<std::string>& gist,
                 const std::optional<std::string>& detail, const std::optional<std::vector<std::string>>& cues,
                 const std::vector<std::string>& evidence);
    json row_to_json(const json& row);

private:
    Database& db;
};

}  // namespace galaxy
