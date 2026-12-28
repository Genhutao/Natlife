"""Conservative promotion gate for Adhara candidates trained from lived traces.

The gate never changes weights. It turns independently measured gains and
regressions into an auditable promote/reject decision. Capability gains alone
cannot override lost generalization, erased-memory uncertainty, or chat loops.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent / "results"
SELECTION = Path(__file__).resolve().parent / "selected_models.json"


def _get(data: dict, path: tuple[str, ...]):
    value: Any = data
    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise KeyError("missing metric: " + ".".join(path))
        value = value[key]
    return value


METRICS: dict[str, tuple[str, tuple[str, ...], int]] = {
    "story.explicit": ("story", ("all", "explicit"), 1),
    "story.weight_only": ("story", ("all", "written"), 1),
    "story.weight_only_both": ("story", ("all", "written_both"), 1),
    "story.after_neutral": ("story", ("all", "after_neutral"), 1),
    "story.aligned_change": ("story", ("all", "aligned_change"), 1),
    "story.wrong_direction": ("story", ("all", "wrong_direction"), -1),
    "joint.chat_repeats": ("joint", ("chat", "consecutive_repeats"), -1),
    "joint.erased_unknown": ("joint", ("events", "all", "erased_unknown"), 1),
    "joint.right_and_changed": ("joint", ("events", "all", "right_and_changed"), 1),
    "joint.loss_per_answer": ("joint", ("loss", "all", "per_answer"), -1),
    "joint.familiar_weight": ("joint", ("recall", "worlds", "written"), 1),
    "joint.familiar_weight_both": ("joint", ("recall", "worlds", "written_both"), 1),
    "joint.new_explicit": ("joint", ("recall", "new", "explicit"), 1),
    "joint.new_wrong_direction": ("joint", ("recall", "new", "wrong_direction"), -1),
    "visit.explicit": ("visit", ("all", "explicit"), 1),
    "visit.weight_only": ("visit", ("all", "written"), 1),
    "visit.weight_only_both": ("visit", ("all", "written_both"), 1),
    "visit.familiar_weight": ("visit", ("groups", "familiar", "written"), 1),
    "visit.familiar_weight_both": ("visit", ("groups", "familiar", "written_both"), 1),
    "visit.novel_explicit": ("visit", ("groups", "novel", "explicit"), 1),
    "visit.novel_wrong_direction": ("visit", ("groups", "novel", "wrong_direction"), -1),
}

CORE = (
    "story.weight_only", "story.weight_only_both", "story.after_neutral",
    "joint.familiar_weight", "joint.familiar_weight_both",
    "visit.weight_only", "visit.weight_only_both",
    "visit.familiar_weight", "visit.familiar_weight_both",
)

# (metric, minimum delta needed to avoid a guardrail violation).
# For higher-is-better metrics this is a regression limit; lower-is-better
# metrics are compared in the same oriented delta space.
GUARDS = {
    "story.explicit": 0.0,
    "story.aligned_change": 0.0,
    "story.wrong_direction": 0.0,
    "joint.chat_repeats": 0.0,
    "joint.erased_unknown": 0.0,
    "joint.right_and_changed": 0.0,
    "joint.loss_per_answer": 0.0,
    "joint.familiar_weight": 0.0,
    "joint.new_explicit": 0.0,
    "joint.new_wrong_direction": 0.0,
    "visit.explicit": 0.0,
    "visit.novel_explicit": 0.0,
    "visit.novel_wrong_direction": 0.0,
}


@dataclass(frozen=True)
class Policy:
    min_core_gains: int = 2
    allowed_guard_drop: float = 0.0


def orient_delta(parent: float, candidate: float, direction: int) -> float:
    return (candidate - parent) * direction


def decide(parent: dict, candidate: dict, policy: Policy = Policy()) -> dict:
    metrics = {}
    for name, (group, path, direction) in METRICS.items():
        a = float(_get(parent[group], path))
        b = float(_get(candidate[group], path))
        delta = (b - a) if direction == 1 else (a - b)
        metrics[name] = dict(
            parent=a, candidate=b, raw_change=round(b - a, 9),
            oriented_delta=round(delta, 9),
            direction="higher" if direction == 1 else "lower",
        )
    gains = [name for name in CORE if metrics[name]["oriented_delta"] > 0]
    losses = [name for name in CORE if metrics[name]["oriented_delta"] < 0]
    violations = []
    for name, floor in GUARDS.items():
        delta = metrics[name]["oriented_delta"]
        if delta < floor - policy.allowed_guard_drop:
            violations.append(dict(metric=name, delta=delta, required_at_least=floor))
    accepted = len(gains) >= policy.min_core_gains and not violations
    return dict(
        decision="accept" if accepted else "reject",
        policy=dict(min_core_gains=policy.min_core_gains, allowed_guard_drop=policy.allowed_guard_drop),
        gains=gains,
        core_losses=losses,
        guardrail_violations=violations,
        metrics=metrics,
    )


def files(tag):
    return dict(
        story=ROOT / f"story_write_r{tag}dev.json",
        joint=ROOT / f"joint_eval{tag}.json",
        visit=ROOT / f"visits_vis{tag}.json",
    )


def load(tag):
    out = {}
    hashes = {}
    for group, path in files(tag).items():
        raw = path.read_bytes()
        out[group] = json.loads(raw)
        hashes[group] = dict(path=str(path.relative_to(ROOT.parent.parent)), sha256=sha256(raw).hexdigest())
    return out, hashes


def selected_tag(path=SELECTION):
    data = json.loads(Path(path).read_text("utf8"))
    if data.get("schema") != "natlife-selected-models-1":
        raise ValueError("unexpected selection registry")
    tag = data.get("adhara", {}).get("tag")
    if not isinstance(tag, str) or not tag.isalnum():
        raise ValueError("missing selected Adhara tag")
    return tag


def result_tag(tag):
    return tag.removeprefix("studio") if tag.startswith("studio") else tag


def require_selected_parent(parent_tag, path=SELECTION):
    baseline = selected_tag(path)
    if result_tag(parent_tag) != result_tag(baseline):
        raise ValueError(
            f"candidate must be compared with selected baseline {baseline}, not {parent_tag}"
        )
    return baseline


def promote(candidate_tag, tag, report, path=SELECTION):
    if report["decision"] != "accept":
        raise ValueError("only an accepted candidate can be promoted")
    data = json.loads(Path(path).read_text("utf8"))
    require_selected_parent(report["parent"], path)
    display = candidate_tag if candidate_tag.startswith("studio") else "studio" + candidate_tag
    data["adhara"] = {"tag": display, "accepted_by": tag}
    data.setdefault("history", []).append(
        {"tag": tag, "candidate": candidate_tag, "decision": "accept"}
    )
    temp = Path(path).with_suffix(Path(path).suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


def run(parent_tag, candidate_tag, tag, promote_if_accepted=False):
    baseline = require_selected_parent(parent_tag)
    parent, parent_files = load(result_tag(parent_tag))
    candidate, candidate_files = load(result_tag(candidate_tag))
    result = decide(parent, candidate)
    report = dict(
        tag=tag,
        parent=parent_tag,
        selected_baseline=baseline,
        candidate=candidate_tag,
        files=dict(parent=parent_files, candidate=candidate_files),
        **result,
        scope=(
            "Offline promotion audit over story write, joint semantics/open chat and repeated visits. "
            "Reject means model weights remain unselected; no runtime weights are modified."
        ),
    )
    if not tag.replace("_", "").isalnum():
        raise ValueError("invalid tag")
    path = ROOT / f"improvement_gate_{tag}.json"
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    if promote_if_accepted and result["decision"] == "accept":
        promote(candidate_tag, tag, report)
    print(result["decision"], "gains", len(result["gains"]), "violations", len(result["guardrail_violations"]), flush=True)
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent-tag", required=True)
    ap.add_argument("--candidate-tag", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--promote-if-accepted", action="store_true")
    args = ap.parse_args()
    run(args.parent_tag, args.candidate_tag, args.tag, args.promote_if_accepted)
