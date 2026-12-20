#pragma once

#include "db.hpp"
#include "memory.hpp"
#include "util.hpp"

#include <string>
#include <vector>

namespace galaxy {

// L4 memory gate: a gradual "memory entrance" between the L3 recovery layer
// (surface cue association) and L4 binding (deliberate, persistent memories).
// High/low power is the overthinking circuit: most turns stay in low-power
// surface talk where memory is only a background influence; when topic
// persistence and intensity rise (and cues stay hot), the gate opens and L4
// memories gradually bind. Topic shifts close the gate and decay bindings.
struct GateOptions {
    std::string thread_id;
    std::string text;
    std::vector<std::string> cues;
    bool roleplay = false;
    bool allow_roleplay = false;
    bool allow_cross_thread = false;
    bool persist = true;
};

class L4Gate {
public:
    explicit L4Gate(Database& d) : db_(d) {}

    // Evaluates the gate, searches L3/L4 candidates, updates bindings/cue heat
    // (unless persist=false), and returns the enriched memory search + state.
    json prepare(const GateOptions& o, MemoryStore& memory);
    // Read-only current gate state + bindings for a thread (or latest thread).
    json state(const std::string& thread_id = "");
    json reset(const std::string& thread_id);

private:
    Database& db_;
};

}  // namespace galaxy
