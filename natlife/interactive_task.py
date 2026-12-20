"""One isolated device episode in a conversation. Only simulator observations reach the policy."""

from copy import copy

from .action_runtime import infer, run_cycle
from .action_world import Sensor, World, tasks
from .gauge_memory import AdaptiveAgency, Prediction

NAMES = {"lamp": "台灯", "pump": "水泵", "fan": "风扇", "radio": "收音机", "none": "设备"}
CASES = {
    "hidden_empty": "查看收音机电量并启动",
    "hesitation": "紧张时启动水泵",
    "missing_charge": "核对没有回执的台灯",
    "false_failure": "风扇的回执与转述冲突",
    "disputed_actor": "查清是谁启动了收音机",
    "other_and_distractor": "核对两台设备的操作人",
    "incorrect_gauge": "台灯试验 · 电量表失准",
    "repaired_gauge": "台灯试验 · 电量表已修复",
}


class DeviceEpisode:
    def __init__(self, case):
        if case not in CASES:
            raise ValueError("unknown case")
        if case in ("incorrect_gauge", "repaired_gauge"):
            self.world = World(("lamp",) if case == "repaired_gauge" else ())
            self.history = (Sensor("goal", "lamp", resource="ready"),)
        else:
            task = next(t for t in tasks() if t.case == case)
            self.world = task.world()
            self.history = task.initial
        self._begin(case)

    @classmethod
    def from_observations(cls, world, events):
        if not events:
            raise ValueError("an initial observation is required")
        result = cls.__new__(cls)
        result.world = world
        result.history = tuple(events)
        result._begin("trial")
        return result

    def _begin(self, case):
        self.case = case
        self.count = 0
        self.prediction = Prediction.begin(self.history[0])
        # Pre-existing outcomes can invalidate a reading, but cannot train a new policy.
        for index, obs in enumerate(self.history[1:], 2):
            if self.prediction is not None:
                self.prediction, _ = self.prediction.observe(obs, index)

    def branch(self):
        branch = copy(self)
        branch.world = World.from_snapshot(self.world.snapshot())
        return branch

    def tick(self, model, memory=None, *, learn=True, receipt=True):
        if memory is not None:
            model = AdaptiveAgency(model, memory)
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
        events, review = run_cycle(model, self.history, self.world, d, receipt=receipt)
        lesson = None
        for index, obs in enumerate(events, len(self.history) + 1):
            if self.prediction is not None:
                self.prediction, evidence = self.prediction.observe(obs, index)
                if memory is not None and learn and evidence is not None:
                    lesson = memory.update(evidence)
        self.history = (*self.history, *events)
        return dict(
            case=self.case,
            lesson=lesson,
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
