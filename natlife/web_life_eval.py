"""Integration check against a running local API, using a fresh isolated web profile."""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

from .continual import digest
from .experience_eval import DEPARTMENTS, job
from .galaxy_runtime import ADAPTERS
from .galaxy_web import Prompt, client
from .web_life import WebLife


async def ask(life, text, *, rid=None, **kwargs):
    req = Prompt(text=text, history=[], temperature=0, limit=64, **kwargs)
    data = []
    async for packet in life.stream(req, rid or uuid4().hex):
        if "[DONE]" not in packet:
            data.append(json.loads(packet[6:]))
    assert not any(row.get("problem") for row in data), list(life.log)
    return dict(
        text="".join(c["delta"]["content"] for d in data for c in d.get("choices", [])),
        events=[d["activity"] for d in data if d.get("activity")],
        feedback=next((d["feedback"] for d in data if d.get("feedback")), None),
    )


async def run():
    folder = ADAPTERS / ("lab_web_" + uuid4().hex)
    life = await WebLife(folder, client, idle_seconds=900).start()
    report = {"sha256": digest(ADAPTERS / "conversation40.pt")}
    try:
        await ask(life, "我昨天上午修了自行车，下午去图书馆还了三本书。", mode="act")
        await ask(life, "我今天在花园里种了薄荷。", mode="act")
        recap = await ask(
            life, "前面我们都聊了些什么？", focus=["我想学素描", "准备学钢琴", "我去图书馆还书"]
        )
        report["recap"] = recap["text"]
        assert all(x in recap["text"] for x in ("素描", "钢琴", "还书"))
        before = await ask(life, "我昨天大概干了啥？")
        report["before"] = before["text"]
        assert (
            "自行车" in before["text"]
            and "还了三本书" in before["text"]
            and "薄荷" not in before["text"]
        )
        both = await ask(life, "请写一段有关大海的散文。", mode="both")
        report["parallel"] = {k: v for k, v in both.items() if k != "feedback"}
        overlap = next(e for e in both["events"] if e["title"] == "并行实测")
        assert both["text"] and float(overlap["text"].split()[1]) > 0
        print("parallel", overlap, flush=True)
        names = "小舟 春雨 黑板 蝴蝶 银河 荷叶 金秋 故里 月牙 铅笔 沙丘 绿洲 远方 峰顶 贝壳 云朵 海浪 火车 清晨 森林 鲸鱼 稻田 音乐盒 雪花 晴天 鹿群 橘子 小狗 钟声 灯笼 松果 草帽".split()
        rows = [job(name, list(DEPARTMENTS)[i % 2]) for i, name in enumerate(names)]
        for row in rows:
            result = await ask(life, row["query"], practice=True)
            life.verify(result["feedback"], row["target"])
        report["pending"] = life.status()["pending"]
        print("pending", report["pending"], flush=True)
        life.idle.idle_seconds = 0.25
        life.idle._wake.set()
        async with asyncio.timeout(360):
            while not life.idle.ideas:
                if life.idle.idle_error:
                    raise life.idle.idle_error
                await asyncio.sleep(0.2)
        life.idle_enabled = False
        life.idle.idle_seconds = 900
        report["idle_idea"] = life.idle.ideas[-1]
        report["index"] = life.status()["weights"]
        print("trained", life.status()["last"], report["index"], flush=True)
        trial = life.learner.state["canary"]
        assert trial
        entry = life.learner.state["history"][-1]
        n = entry["heldout"]
        report["heldout"] = n
        for key in ("before", "after"):
            report["scores_" + key] = dict(
                heldout=sum(x["passed"] for x in entry[key][:n]),
                controls=sum(x["passed"] for x in entry[key][n:]),
                control_count=len(entry[key]) - n,
            )
        metrics = entry["metrics"]
        report["metrics"] = {k: v for k, v in metrics.items() if k not in ("data", "parent", "output")}
        report["rank"] = metrics["rank"]
        report["trainable"] = metrics["trainable"]
        used = set()
        for i, name in enumerate("纸飞机 黄昏 峡谷 礼物".split()):
            item = job(name, list(DEPARTMENTS)[i % 2])
            rid = next(
                str(j)
                for j in range(10000)
                if str(j) not in used and life.learner.route(str(j)) == trial["path"]
            )
            used.add(rid)
            result = await ask(life, item["query"], practice=True, rid=rid)
            life.verify(result["feedback"], item["target"])
        await life.close()
        life = await WebLife(folder, client, idle_seconds=900).start()
        report["active"] = life.status()["trained"]
        after = await ask(life, "昨天我干了什么？")
        report["after"] = after["text"]
        report["sources"] = life.status()["l2"]
        report["themes"] = life.status()["l3"]
        assert (
            "自行车" in after["text"] and "还了三本书" in after["text"] and "薄荷" not in after["text"]
        )
        report["blind"] = []
        for i, name in enumerate("小船 书店 玻璃窗 古城 竹林 脚印 雨伞 水塘".split()):
            item = job(name, list(DEPARTMENTS)[i % 2])
            result = await ask(life, item["query"])
            report["blind"].append(
                dict(query=item["query"], expected=item["target"], actual=result["text"])
            )
        report["habit"] = result["events"]
        report["passed"] = bool(
            report["active"]
            and report["index"]
            and any(e["title"] == "习惯快路由" for e in result["events"])
            and sum(e["expected"] == e["actual"] for e in report["blind"]) >= 6
        )
        print("result", report["passed"], flush=True)
        Path("natlife/results/web_life.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )
        return report["passed"]
    finally:
        await life.close()


if __name__ == "__main__":
    raise SystemExit(int(not asyncio.run(run())))
