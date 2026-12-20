"""Long interference and cue recall evaluation. Synthetic local history only."""

import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .life_memory import LifeMemory


def run():
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp:
        m = LifeMemory(tmp)
        today = date(2027, 1, 30)
        try:
            # Bulk historical fixture via the same patch store; normal ingestion tested separately.
            for i in range(1200):
                d = today - timedelta(days=1200 - i)
                tag = f"{i:04d}"
                m.mem.remember_episode(
                    scope="web",
                    gist=f"中午我在远山{tag}店吃了餐点{tag}",
                    details=[tag],
                    time_ref=d.isoformat(),
                    source_refs=["sample-" + tag],
                    theme="午餐",
                    cues=["午餐", tag],
                )
            for text in (
                "昨天晚上我在小楼吃了鱼。",
                "24天前我和同学发生了激烈争吵。",
                "今天中午我吃了水果。",
            ):
                assert m.remember(text, today)
            pairs = list(
                zip(
                    "梅山 梅林 梅花 松山 松林 松花 青山 青林 青花 雪山 雪林 雪花".split(),
                    "鱼丸 蛋卷 凉皮 馄饨 拉面 春卷 酸奶 米线 茶蛋 面包 烤鱼 薄饼".split(),
                    strict=True,
                )
            )
            for i, (place, food) in enumerate(pairs):
                assert m.remember(f"{35 + i}天前中午我在{place}餐馆吃了{food}。", today)
            m.close()
            m = LifeMemory(tmp)

            def ask(q):
                return m.recall(q, today)

            recent = ask("我昨天中午吃的啥？")
            distant = ask("我24天前中午吃的啥？")
            salient = ask("24天前我和谁争吵了？")
            blind = 0
            for i in range(7, 1190, 13):
                tag = f"{i:04d}"
                r = ask(f"之前在远山{tag}店中午吃的是什么？")
                blind += int(len(r.ids) == 1 and f"餐点{tag}" in r.text)
            r = ask("我24天前中午吃的啥，线索是远山1176店？")
            counts = dict(
                total=len(m.rows("episode")),
                weights=m.cues.weights.numel(),
                named=blind,
                queries=len(range(7, 1190, 13)),
                recent=recent.text,
                distant=distant.text,
                clue=r.text,
                salient=salient.text,
            )
            counts["similar_names"] = sum(
                food in ask(f"之前在{place}餐馆中午我吃了什么？").text for place, food in pairs
            )
            counts["missing_location"] = not ask("之前在雪松餐馆中午我吃了什么？").ids
            counts["forget"] = bool(
                r.ids and m.forget(r.ids[0]) and not ask("24天前中午我吃了什么，线索是远山1176店？").ids
            )
            counts["passed"] = bool(
                counts["similar_names"] == len(pairs)
                and counts["missing_location"]
                and counts["forget"]
                and blind == counts["queries"]
                and "1199" in recent.text
                and "鱼" not in recent.text
                and not distant.ids
                and "1176" in r.text
                and "争吵" in salient.text
            )
            Path("natlife/results/cue_memory.json").write_text(
                json.dumps(counts, ensure_ascii=False, indent=2), encoding="utf8"
            )
            print(counts)
            return counts["passed"]
        finally:
            m.close()


if __name__ == "__main__":
    raise SystemExit(int(not run()))
