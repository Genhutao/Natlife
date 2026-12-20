#pragma once

#include "config.hpp"
#include "db.hpp"
#include "util.hpp"

#include <atomic>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace galaxy {

struct HttpResult {
    long status = 0;
    std::string body;
    std::string error;
};

HttpResult http_request(const std::string& method, const std::string& url, const std::string& body,
                        const std::map<std::string, std::string>& headers, double timeout_sec);

class ProviderError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct ProviderResult {
    std::string text;
    std::string model;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    json raw = json::object();
    double latency_ms = 0.0;
};

class MockProvider {
public:
    explicit MockProvider(std::vector<json> script = {});
    ProviderResult chat(const json& messages, int max_tokens = 512, double temperature = 0.3);
    int call_count() const;

private:
    mutable std::mutex mu_;
    std::deque<json> script_;
    int calls_ = 0;
    ProviderResult default_reply(const json& messages);
};

class OpenAICompatProvider {
public:
    OpenAICompatProvider(std::string base_url, std::string api_key, std::string model, double timeout = 45.0,
                         double temperature = 0.3, int max_tokens = 512, bool json_mode = false);
    ProviderResult chat(const json& messages, int max_tokens = -1, double temperature = -1.0);
    std::string endpoint() const;
    const std::string& model() const { return model_; }
    const std::string& base_url() const { return base_url_; }

private:
    std::string base_url_;
    std::string api_key_;
    std::string model_;
    double timeout_;
    double temperature_;
    int max_tokens_;
    // request response_format=json_object; auto-disabled on 400/422. Atomic because
    // chat() may run outside the hub mutex (concurrent requests share this provider).
    std::atomic<bool> json_mode_{false};
};

struct ProviderPlan {
    std::string primary = "mock";
    std::vector<std::string> fallbacks;
};

class ProviderRouter {
public:
    ProviderRouter(const Config& cfg, MockProvider& mock, OpenAICompatProvider* upstream, OpenAICompatProvider* local);
    ProviderPlan plan(const std::string& requested) const;
    ProviderResult chat(const json& messages, const std::string& requested, int max_tokens, double temperature,
                        json& meta, std::vector<std::string>& warnings);

private:
    const Config& cfg_;
    MockProvider& mock_;
    OpenAICompatProvider* upstream_;
    OpenAICompatProvider* local_;
};

class LocalWorker {
public:
    LocalWorker(const Config& cfg, Database& db, OpenAICompatProvider* local);
    bool available() const { return local_ != nullptr; }
    json status();
    json recent_jobs(int limit = 20);
    json l4_heuristic(const std::string& query, const json& memory_items, const json& self_state, const json& world,
                      const json& gate = json::object(), const json& persona = json::object());

    json l4_brief(const std::string& query, const std::vector<std::string>& cues, const json& memory_items,
                  const json& self_state, const json& world, const json& persona, const std::string& thread_id = "",
                  const json& gate = json::object());
    json extract_memory(const std::string& text, bool roleplay = false, const std::string& thread_id = "");
    json validate_output(const json& parsed, const json& world, const json& persona, const std::string& thread_id = "");
    json classify_sensitive(const std::string& text, const std::string& thread_id = "");
    json consolidate(const json& items, const std::string& query = "", const std::string& thread_id = "");
    json summarize_actions(const json& self_state, const std::string& thread_id = "");

    json record_job(const std::string& kind, const std::string& thread_id, const json& output,
                    const std::string& worker, const std::string& model, double ms, const std::string& error = "");

private:
    const Config& cfg_;
    Database& db_;
    OpenAICompatProvider* local_;
    std::optional<json> call_local_json(const std::string& prompt, double& ms, std::string& err);
};

}  // namespace galaxy
