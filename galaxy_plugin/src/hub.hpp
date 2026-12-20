#pragma once

#include "config.hpp"
#include "db.hpp"
#include "events.hpp"
#include "l4_gate.hpp"
#include "memory.hpp"
#include "persona.hpp"
#include "prompt.hpp"
#include "providers.hpp"
#include "world.hpp"

#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace galaxy {

struct ApiError : public std::runtime_error {
    int status;
    std::string code;
    ApiError(int s, std::string c, const std::string& msg) : std::runtime_error(msg), status(s), code(std::move(c)) {}
};

struct ChatParams {
    std::string text;
    std::string thread_id;
    std::string title;
    std::string kind;
    std::string platform = "web";
    std::string user_id;
    bool has_roleplay = false;
    bool roleplay = false;
    bool has_role = false;
    json role = nullptr;
    std::vector<std::string> cues;
    bool allow_cross_thread = false;
    bool allow_roleplay = false;
    std::string provider = "auto";
    int max_tokens = 0;
    double temperature = -1.0;
    bool include_prompt = false;
    json metadata = json::object();
    json external_history = json::array();
    std::string extra_system;
};

struct OpenAIResult {
    int status = 200;
    json body = json::object();
    bool stream = false;
    std::string sse;
};

class PersonHub {
public:
    explicit PersonHub(Config cfg);

    const Config& config() const { return cfg_; }

    // health / state
    json health();
    json public_config();
    json state();

    // events / threads / cues
    json events(const EventFilter& f);
    json event_detail(const std::string& id);
    json threads(int limit);
    json create_thread(const json& body);
    json thread_detail(const std::string& id, int event_limit = 100);
    json link_threads(const std::string& id, const json& body);
    json set_role(const std::string& id, const json& body);
    json clear_role(const std::string& id);
    json cues(const std::string& thread_id, const std::string& q, int limit);

    // persona
    json persona(int history_limit, const std::string& proposal_status, int proposal_limit,
                 const std::string& roles_filter);
    json persona_propose(const json& body);
    json persona_update(const json& body);
    json persona_confirm(const json& body);
    json persona_rollback(const json& body);
    json persona_promote_role(const json& body);
    json persona_history(int limit);
    json persona_proposals(const std::string& status, int limit);

    // feedback
    json feedback(const json& body);
    json feedback_list(int limit);

    // world / actions / outbox
    json world();
    json world_act(const json& body);
    json actions(const std::string& thread_id, int limit);
    json action_record(const json& body);
    json self_state(const std::string& thread_id, int limit);
    json outbox_list(const std::string& status, int limit);
    json outbox_enqueue(const json& body);
    json outbox_get(const std::string& id);
    json outbox_deliver(const std::string& id, const json& body);

    // memory
    json memory_list(const std::string& thread_id, bool include_deleted, int limit, const std::string& kind);
    json memory_add(const json& body);
    json memory_search(const json& body);
    json memory_forget(const json& body);
    json memory_correct(const json& body);
    json memory_consolidate(const json& body);

    // context / prompts
    json context(const json& body);
    json prompts(int limit);
    json prompt_get(const std::string& id);

    // chat / ingress / openai
    json chat(const json& body);
    json ingress(const std::string& platform, const json& body);
    json channels();
    OpenAIResult v1_chat(const json& body);

    // dsh bridge
    json dsh_prepare(const json& body);
    json dsh_observe(const json& body);

    // local worker
    json local_worker_status();
    json local_worker_run(const json& body);
    json local_jobs(int limit);

    // concept-map projections (lightweight; see CONCEPT_MAP_INTEGRATION.md)
    json self_core();
    json timeline(const std::string& thread_id, int limit, const std::optional<int64_t>& before_seq);
    json world_model();
    json pulse();
    json ext_world(const json& body);
    json extensions();

    // L4 memory gate (gradual L3 recovery → L4 binding; high/low-power circuit)
    json l4_gate_evaluate(const json& body);
    json l4_gate_get(const std::string& thread_id);
    json l4_gate_reset(const std::string& thread_id);

private:
    Config cfg_;
    Database db_;
    ThreadRegistry threads_;
    EventLog events_;
    PersonaStore persona_;
    MemoryStore memory_;
    L4Gate l4_gate_;
    WorldStore world_;
    Outbox outbox_;
    ActionLedger ledger_;
    MockProvider mock_;
    std::unique_ptr<OpenAICompatProvider> upstream_;
    std::unique_ptr<OpenAICompatProvider> local_provider_;
    ProviderRouter router_;
    LocalWorker worker_;
    std::recursive_mutex mu_;

    json ensure_thread_locked(const std::string& thread_id, const std::string& kind, const std::string& title,
                              const std::string& summary = "", const json& tags = json::array());
    json history_from_thread(const std::string& thread_id, bool roleplay, const std::string& exclude_event_id = "");
    json normalize_role_input(const json& raw);
    json store_prompt_locked(const CompiledPrompt& compiled, const std::string& provider, const std::string& thread_id,
                             std::vector<std::string>& event_ids);
    json emit_local_job_locked(const std::string& kind, const json& result, const std::string& thread_id,
                               std::vector<std::string>& event_ids);
    json local_job_by_id(const std::string& id);
    void store_memory_items_locked(const std::string& thread_id, bool roleplay, const json& items,
                                   const std::string& origin, bool check_sensitive_local,
                                   json& writes, json& skipped, std::vector<std::string>& warnings,
                                   std::vector<std::string>& event_ids, std::vector<std::string>& action_ids,
                                   json& sensitive_jobs);
    json consolidate_impl_locked(const json& body);
    json chat_impl_locked(const ChatParams& p);
    json context_impl_locked(const json& body, bool ensure_thread);
    json dsh_prepare_impl_locked(const json& body);
    json dsh_observe_impl_locked(const json& body);
    json local_worker_run_locked(const json& body);
    json self_core_locked();
    json pulse_locked();
    json world_model_locked();
};

}  // namespace galaxy
