#pragma once

#include "db.hpp"
#include "util.hpp"

#include <optional>
#include <string>
#include <vector>

namespace galaxy {

json default_persona();
std::string canonical_digest(const json& groups);

class PersonaStore {
public:
    explicit PersonaStore(Database& d) : db(d) { ensure_default(); }

    json get();
    json projection(const json& role = json(nullptr));
    json history(int limit = 50);
    json proposals(const std::string& status = "pending", int limit = 50);

    json propose(const std::string& group, const std::string& field, const json& value,
                 const std::string& mode = "user_edit", const std::string& reason = "",
                 const std::vector<std::string>& evidence = {}, const std::string& thread_id = "");
    json confirm(const std::string& proposal_id, bool approved = true, const std::string& actor = "user");
    json update(const std::string& group, const std::string& field, const json& value,
                const std::string& mode = "user_edit", const std::string& reason = "",
                const std::vector<std::string>& evidence = {}, bool confirmed = false,
                const std::string& thread_id = "", const std::string& actor = "user");
    json update_relationship(const std::string& person, const json& closeness, const json& trust,
                             const json& abandonment_sensitivity, const std::string& thread_id = "",
                             const std::string& reason = "", const std::vector<std::string>& evidence = {},
                             bool confirmed = false);
    json promote_role(const json& role, const std::string& thread_id = "", const std::string& reason = "",
                      bool confirmed = false, const std::vector<std::string>& evidence = {});
    json persistent_roles(bool active_only = false);
    json rollback(int version, const std::string& actor = "user", const std::string& reason = "rollback");

    static json coerce_value(const std::string& group, const std::string& field, const json& value);

private:
    Database& db;
    void ensure_default();
    json record_change(const json& old_groups, const json& new_groups, const std::string& group,
                       const std::string& field, const std::string& mode, const std::string& reason,
                       const std::vector<std::string>& evidence, const std::string& thread_id,
                       const std::string& actor, const json& old_value, const json& new_value);
};

}  // namespace galaxy
