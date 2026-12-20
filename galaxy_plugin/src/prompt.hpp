#pragma once

#include "util.hpp"

#include <string>
#include <vector>

namespace galaxy {

struct ParsedOutput {
    std::string speech;
    json actions = json::array();
    json memory_writes = json::array();
    json outbox = json::array();
    json state_updates = json::array();
    json citations = json::array();
    std::string internal_notes;
    bool fallback = false;
    std::string fallback_kind;
    std::vector<std::string> warnings;
};

ParsedOutput parse_model_output(const std::string& raw);
std::string normalize_target(const std::string& target);
json normalize_action(const json& raw);

struct PromptInput {
    std::string user_text;
    json history = json::array();
    std::vector<std::string> cues;
    std::vector<std::string> ignored_cues;
    json role = nullptr;
    bool roleplay = false;
    json persona = json::object();
    json persistent_roles = json::array();
    json world = json::object();
    json phone = json::object();  // phone inbox projection (gated by whether phone is held)
    json self_state = json::object();
    json memory_search = json::object();
    json l4 = json::object();
    json thread = nullptr;
    json thread_links = json::array();
    bool allow_cross_thread = false;
    std::string extra_system;
    int max_chars = 9000;
    int max_history_turns = 6;
    int max_history_chars = 1600;
    std::string provider;
};

struct CompiledPrompt {
    std::string system;
    json messages = json::array();
    json sections = json::array();
    std::string hash;
    int chars = 0;
    int estimated_tokens = 0;
    bool truncated = false;
    json truncated_sections = json::array();  // section names whose text was shortened
    json metrics = json::object();
};

CompiledPrompt compile_prompt(const PromptInput& in);

// Lightweight world-model projection: deterministic predicted branches from the
// current observed world. Never mutates state; epistemic = "predicted".
json predict_world_branches(const json& world);

}  // namespace galaxy
