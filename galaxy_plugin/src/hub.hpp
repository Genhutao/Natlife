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
    // Layered consciousness/maintenance turn: explicit `layered` flag (or
    // `mode:"layered"`); when unset, config.layered_mind decides.
    bool has_layered = false;
    bool layered = false;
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

// External messaging platforms (QQ/Bilibili/WeChat/Telegram/Discord/Slack/SMS/...)
// are phone-gated: their messages land on the phone inbox and only become visible
// / trigger the AI after it has the phone (take phone / phone_look). Direct
// conversation channels (web/dsh/openai/cli/generic) keep immediate ingress.
bool is_phone_gated_platform(const std::string& platform);

// RAII helper: release PersonHub's recursive mutex around slow external I/O
// (upstream/local LLM calls) and reacquire it on scope exit. The caller must hold
// the hub mutex exactly once when constructing this guard. Public entry points
// (chat/ingress/v1_chat/dsh_prepare/local_worker_run/consolidate) lock once before
// delegating to *_locked implementations, so the guard's unlock releases the hub
// for other HTTP requests (UI polling, state/events, other chats) while a model
// call is in flight. Do not use it inside a helper that may itself be called with
// the mutex already nested (depth > 1).
class HubUnlockGuard {
public:
    explicit HubUnlockGuard(std::recursive_mutex& m) : m_(m) { m_.unlock(); }
    ~HubUnlockGuard() { m_.lock(); }
    HubUnlockGuard(const HubUnlockGuard&) = delete;
    HubUnlockGuard& operator=(const HubUnlockGuard&) = delete;

private:
    std::recursive_mutex& m_;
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

    // world / actions / outbox / phone inbox
    json world();
    json world_act(const json& body);
    // Layered environment / maintenance layer: fixed anchors + dynamic props,
    // agent position/body, phone screen, and maintenance tools (used by the
    // maintenance layer, never exposed to the consciousness prompt).
    json environment();
    json maintenance_tools();
    json maintenance_act(const json& body);  // direct maintenance tool call (UI/tests/human)
    json maintenance_time(const json& body);  // set/advance/sync-real the in-world clock
    json weather_refresh();                   // force network weather sync
    // ai_view=true masks message content/unread/pending when the phone is not held
    // (the AI-facing view used by DSH tools); observer (default) is for the human UI.
    json phone_inbox(const std::string& thread_id, const std::string& status, int limit, bool ai_view = false);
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
    // ai_view=true hides phone-gated external-message events/content while the
    // phone is not held (AI-facing timeline); observer (default) is for the human UI.
    json timeline(const std::string& thread_id, int limit, const std::optional<int64_t>& before_seq,
                  bool ai_view = false);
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
    // phone inbox / device gating helpers (phone.cpp)
    json phone_summary_locked(const std::string& thread_id = "", const std::string& status = "", int limit = 50,
                              bool ai_view = false);
    json phone_enqueue_locked(const std::string& platform, const std::string& channel, const std::string& sender,
                              const std::string& user_id, const std::string& content, const std::string& kind,
                              const std::string& external_message_id, const std::string& thread_id, const json& meta);
    json phone_deliver_pending_locked(const std::string& trigger, const std::string& skip_message_id = "");
    json phone_reply_locked(const std::string& content, const std::string& message_id, const std::string& channel,
                            const std::string& to, const std::string& thread_id);
    json execute_action_locked(const std::string& intent, const std::string& target, const json& params,
                               const std::string& thread_id, const std::string& actor, bool roleplay);
    json phone_prompt_locked(const std::string& thread_id);
    bool phone_held_locked();
    // maintenance / surroundings layer (maintenance.cpp)
    // allow_weather_sync: permit a blocking network weather fetch when the cache
    // is missing/stale (chat/environment yes; dsh_prepare/state no).
    json surroundings_locked(bool allow_weather_sync = false);
    // Maintenance standby loop: called by the `sleep` tool after continuity
    // checks pass. "想/做" decided sleep; the maintenance layer stands by until
    // morning and may probabilistically wake the agent for grounded night events
    // (thunder from synced weather, many phone notifications, insomnia inferred
    // from today's behavior). Returns {ok, world_update, world_update...}.
    json standby_sleep_locked(const std::string& thread_id, bool roleplay,
                              std::vector<std::string>& event_ids);
    // Execute a consciousness `doing` phrase through the maintenance tool layer:
    // plan → precheck continuity → execute tools → register props / update body,
    // phone screen and environment → return world_update + blocked/missing info.
    json maintenance_execute_locked(const std::string& doing, const std::string& thought,
                                    const std::string& thread_id, bool roleplay,
                                    std::vector<std::string>& event_ids,
                                    std::vector<std::string>& warnings,
                                    json& action_results, json& executed_actions,
                                    std::vector<std::string>& action_ids,
                                    json& outbox_items, json& outbox_ids,
                                    int& actions_failed, json& maintenance_out);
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
