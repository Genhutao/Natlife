"""Synthetic, in-memory tests only. No running N1 service or weights are required."""

import json
from datetime import date

import pytest

from natlife import open_dialogue_audit as audit


class Conversation:
    def __init__(self, reply="你能多说一点吗？"):
        self.turn = 0
        self.reply = reply
        self.requests = []

    def step(self, text, day):
        self.turn += 1
        self.requests.append((text, day))
        return dict(turn=self.turn, text=self.reply, role="none", sources=[])


def test_fresh_groups_real_followups_and_reproducibility():
    instances = []

    def fresh():
        instances.append(Conversation())
        return instances[-1]

    day = date(2027, 1, 4)
    report = audit.run_local(fresh, seed=4281, day=day)
    assert report == audit.run_local(Conversation, seed=4281, day=day)
    assert report["dialogues"] != audit.run_local(Conversation, seed=4282, day=day)["dialogues"]
    assert len(instances) == report["dialogue_count"] == len(audit.RUBRICS)
    assert report["turn_count"] == sum(len(c.requests) for c in instances)
    assert report["human_review"]["verdicts"] == []
    assert report["human_review"]["status"] == "pending"
    for group, instance in zip(report["dialogues"], instances, strict=True):
        assert group["review"] and group["turns"][0]["turn"] == 1
        assert instance.requests == [(r["question"], day) for r in group["turns"]]
        follow = next(r for r in group["turns"] if "follow_up" in r)
        info = follow["follow_up"]
        assert info["mode"] == "question"
        assert info["previous_turn"] == follow["turn"] - 1
        assert info["quote"] in group["turns"][follow["turn"] - 2]["reply"]
        assert info["quote"] in follow["question"]
    assert report["surface"]["repeat_verbatim"]["count"] > 0
    assert report["objective"]["ordered_route_present"] == {"count": 0, "total": 3}


def test_follows_current_reply_and_respects_web_budget():
    for reply, mode in [(" ", "silence"), ("不确定。", "uncertain"), ("🌳" * 140, "statement")]:
        report = audit.run_local(lambda: Conversation(reply), seed=8042)
        for group in report["dialogues"]:
            for row in group["turns"]:
                if "follow_up" in row:
                    assert row["follow_up"]["mode"] == mode
                    if mode == "silence":
                        assert "quote" not in row["follow_up"]
                    else:
                        assert row["follow_up"]["quote"] in reply
                        assert row["follow_up"]["quote"] in row["question"]
                # Generated Chinese and punctuation each cost one symbol.
                assert sum(4 if x == "🌳" else 1 for x in row["question"]) <= 94


def test_follow_up_branches_on_answer_content():
    cue = dict(probe="还要什么线索？", anchor="客厅", matched="你怎么想到那里的？")
    found, detail = audit.follow_up("我猜在客厅。", cue)
    unsure, other = audit.follow_up("不太清楚。", cue)
    assert detail["mode"] == "detail" and "客厅" in found and cue["matched"] in found
    assert other["mode"] != "detail" and cue["probe"] in unsure and "客厅" not in unsure


def test_surface_hit_does_not_hide_wrong_path_or_fabricated_reference():
    out = dict(
        text="肯定不在画室。", turn=7, sources=[1, 2, 6, 8],
        focus={"provenance": {"routes": [[6, 1]], "revised": [2]}},
    )
    expected = dict(route=[1, 6], exclude=[2, 3], mentions=["画室"])
    objective, surface = audit.measurements(out, 7, expected, [])
    assert surface["all_strings_present"]
    assert not objective["refs_in_bounds"]
    assert not objective["ordered_route_present"]
    assert objective["required_sources_present"]
    assert objective["extraneous_support_present"]
    out.update(sources=[1, 6])
    out["focus"]["provenance"].update(routes=[[1, 6]], related=[3])
    objective, _ = audit.measurements(out, 7, expected, [])
    assert objective["ordered_route_present"]
    assert not objective["extraneous_support_present"]


class Socket:
    def __init__(self):
        self.requests = []
        self.frames = [dict(type="ready", profiles_available=True, journal_available=True)]
        self.turn = 0

    def send(self, message):
        req = json.loads(message)
        self.requests.append(req)
        action = req["action"]
        if action in ("journal", "profile"):
            frame = {"type": action, action: {"enabled": False}}
        elif action == "auto":
            frame = dict(type="auto", auto=False)
        elif action == "reset":
            self.turn = 0
            frame = dict(type="reset", auto=False, profile=None, journal={"enabled": False})
        else:
            assert action == "say"
            self.turn += 1
            self.frames.append(dict(type="activity"))
            frame = dict(type="step", input=req["text"], text="好呀", turn=self.turn)
        self.frames.append(frame)

    def recv(self, timeout):
        return json.dumps(self.frames.pop(0))


def test_ws_disables_persistence_before_any_say_and_resets_between_groups():
    ws = Socket()
    report = audit._session(ws, seed=9)
    assert ws.requests[:3] == [
        dict(action=key, enabled=False) for key in ("journal", "profile", "auto")
    ]
    assert ws.requests[3] == dict(action="reset")
    assert sum(req["action"] == "reset" for req in ws.requests) == report["dialogue_count"]
    assert sum(req["action"] == "say" for req in ws.requests) == report["turn_count"]
    assert all("handle" not in req for req in ws.requests)
    assert not any(report["isolation"].values())


@pytest.mark.parametrize("broken", ["ready", "profile", "journal", "auto", "reset"])
def test_missing_or_failed_isolation_blocks_prompts(broken):
    class Broken(Socket):
        def recv(self, timeout):
            frame = self.frames.pop(0)
            if frame["type"] == broken:
                if broken == "ready":
                    frame.pop("profiles_available")
                elif broken == "reset":
                    frame["journal"]["enabled"] = True
                elif broken == "auto":
                    frame["auto"] = True
                else:
                    frame[broken] = {"enabled": False, "failed": True}
            return json.dumps(frame)

    ws = Broken()
    with pytest.raises(RuntimeError):
        audit._session(ws, seed=9)
    assert all(req["action"] != "say" for req in ws.requests)


def test_safe_tags_and_local_session(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "RESULTS", tmp_path)
    with pytest.raises(ValueError):
        audit.save_report({}, "../elsewhere")
    with pytest.raises(ValueError):
        audit.run_ws("18146/elsewhere")
    conversation = Conversation()
    with pytest.raises(ValueError, match="fresh"):
        audit.run_local(lambda: conversation, seed=403)
    report = audit.run_local(Conversation, seed=403)
    path = audit.save_report(report, "trial_7")
    assert path.name == "open_dialogue_trial_7.json"
    assert json.loads(path.read_text(encoding="utf8")) == dict(report, tag="trial_7")
