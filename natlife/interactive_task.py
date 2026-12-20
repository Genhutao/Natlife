"""One isolated device episode in a conversation. Only simulator observations reach the policy."""

from copy import copy

from .action_runtime import infer, run_cycle
from .action_world import World, tasks

NAMES = {"lamp": "台灯", "pump": "水泵", "fan": "风扇", "radio": "收音机", "none": "设备"}
CASES = {
    "hidden_empty": "查看收音机电量并启动",
    "hesitation": "紧张时启动水泵",
    "missing_charge": "核对没有回执的台灯",
    "false_failure": "风扇的回执与转述冲突",
    "disputed_actor": "查清是谁启动了收音机",
    "other_and_distractor": "核对两台设备的操作人",
}


class DeviceEpisode:
    def __init__(self, case):
        if case not in CASES:
            raise ValueError("unknown case")
        task = next(t for t in tasks() if t.case == case)
        self.world = task.world()
        self.history = task.initial
        self.case = case
        self.count = 0

    def branch(self):
        branch = copy(self)
        branch.world = World.from_snapshot(self.world.snapshot())
        return branch

    def tick(self, model):
        d = infer(model, self.history)
        self.count += 1
        report = "none"
        if d.mode == "wait":
            report = (
                "success_" + d.owner
                if d.status == "success" and d.owner in ("self", "other")
                else "stuck"
            )
        elif d.status == "conflict":
            report = "contradiction"
        elif d.action == "refill":
            report = "charge"
        elif d.action == "start":
            report = "try_start"
        elif d.action == "inspect":
            report = "probe" if d.status == "planned" else "verify"
        events, review = run_cycle(model, self.history, self.world, d)
        self.history = (*self.history, *events)
        return dict(
            case=self.case,
            device=NAMES[d.focus],
            mode=d.mode,
            action=d.action,
            report=report,
            owner=d.owner,
            status=d.status,
            mood=d.mood,
            finished=d.mode == "wait",
            number=self.count,
            parallel=bool(review and review["parallel"]),
            overlap_us=review.get("overlap_us", 0.0) if review else 0.0,
            signals=[dict(event=e.event, value=e.value, resource=e.resource) for e in events],
            evidence=d.sources,
        )
