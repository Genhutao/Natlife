"""Measure off-topic links and precise cues with a synthetic archive."""

import json
import time
from datetime import date, timedelta
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .idle_evidence import associate
from .life_memory import LifeMemory


def run():
    torch.set_num_threads(1)
    today = date(2026, 12, 20)
    places = [
        a + b + "书店"
        for a, b in product("青深浅蓝紫红白碧黑黄秋春冬夏风雨墨金银月", "山水园街林溪湖泉花石江松桥竹川")
    ]
    with TemporaryDirectory() as tmp:
        m = LifeMemory(tmp)
        for i, place in enumerate(places):
            for j, activity in enumerate(("借了词典", "买了画册", "还了图书", "读了散文")):
                m.mem.remember_episode(
                    scope="web",
                    gist=f"我在{place}{activity}",
                    details=[activity],
                    time_ref=(today - timedelta(days=2 + j * 8)).isoformat(),
                    source_refs=[f"sample-{i}-{j}"],
                    theme="阅读",
                    cues=[place],
                    metadata={"source": "user"},
                )
        m.close()
        m = LifeMemory(tmp)
        try:
            checks = []
            for i, place in enumerate(places[::10]):
                activity = ("借了词典", "买了画册", "还了图书", "读了散文")[i % 4]
                checks.extend(
                    [
                        (f"我之前在{place}{activity[:2]}什么？", f"我在{place}{activity}"),
                        (f"我在{place[:2]}岛书店借了什么？", None),
                        (f"我昨天在{place}买了什么？", None),
                    ]
                )
            times = []
            failures = []
            for q, expected in checks:
                start = time.perf_counter()
                link = associate(q, m, today=today)
                times.append(1000 * (time.perf_counter() - start))
                actual = m.mem.store.get(link.source).gist if link else None
                if actual != expected:
                    failures.append(dict(q=q, expected=expected, actual=actual))
            report = dict(
                episodes=len(m.rows("episode")),
                queries=len(checks),
                positive=sum(bool(e) for q, e in checks),
                passed=len(checks) - len(failures),
                failures=failures,
                p95_ms=round(sorted(times)[int(0.95 * len(times))], 2),
            )
            Path("natlife/results/idle_evidence.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
            )
            print(report["passed"], report["queries"], report["p95_ms"], failures[:2])
            return not failures
        finally:
            m.close()


if __name__ == "__main__":
    raise SystemExit(int(not run()))
