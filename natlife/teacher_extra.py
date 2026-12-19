"""Additional short, local teacher dialogues. Cache only completed responses."""

import json
from pathlib import Path

from .context_eval import LlamaServerClient, SYSTEM

PROMPTS = {
    "emotion": """我的第一张摄影作品被杂志选上了！
我练琴半年了，今天终于完整弹完一首曲子。
我做的饭被全家夸了，开心得不得了。
我好不容易鼓起勇气，结果被拒绝了。
小狗走丢了，我什么都不想干。
我在新城市没朋友，有点孤单。
组会上我说错话了，现在好尴尬。
我马上就要上台了，手心都是汗。
我很生气，可又不想伤害朋友。
今天心情很糟，别讲道理，陪我坐一会儿好吗？
比赛进了决赛！你猜我有多开心？
我换了新工作，既兴奋又害怕。
我有点想家，特别想念家里的早餐。
终于把欠下的作业补完了，松了口气。
排练这么久却没选上，心里空落落的。
有人在背后说我坏话，我很委屈。
我做错了事，想道歉但开不了口。
我最近好累，不想听建议，只想被理解。
我的画第一次卖出去了，你也会为我高兴吗？
我担心明天的答辩，怕自己说不清楚。""",
    "roleplay": """你是老船长，海上起雾了，向水手下令。
扮演一位宫廷骑士，敌人已到城外，你对公主说什么？
请用侦探的语气问我两个关于失踪戒指的问题。
假装你是只小猫，用叫声回应我拿来的鱼干。
你是戏院的报幕员，请介绍今晚的皮影戏。
请扮演一个园丁，给刚发芽的花写一句话。
你是一位咖啡师，我喜欢酸甜的口味，给我推荐一杯。
你是一位诗人，请用两行诗描述秋天的河。
你是博物馆讲解员，向孩子们介绍青铜器。
像耐心的数学老师一样，给我举个分数的例子。
扮演一个天文学家，给小朋友讲讲月亮。
作为面试官，你会怎么追问我的项目经历？
现在你是我的老同学，十年没见了，打个招呼吧。
像一个武侠小说里的掌柜，招呼刚进店的客人。
扮演一位温柔的电台主持人，跟深夜还在工作的人说晚安。
做个古董店的老板，介绍这只怀表。
请扮演一位森林向导，我们迷路了。
你是一条守护宝箱的龙，有人靠近了。
请用足球解说的语气描述比赛最后一分钟的进球。
扮演一名图书管理员，告诉我怎么借书。""",
    "general": """怎样把大任务拆成容易完成的小步骤？
用一个生活中的例子解释什么是惯性。
给一位帮我搬家的朋友写一句感谢的话。
改得礼貌一点：马上把表格给我！
路上堵车，帮我写一条迟到十分钟的短信。
解释一下为什么冰会浮在水面上。
把“今天的天空很美”翻译成英文。
用一句话介绍图书馆的作用。
给我的旅行日记取个四字标题。
怎样减少开会浪费的时间？只给一条建议。
请说明月亮为什么有阴晴圆缺。
给我两个适合春游的活动。
雨后为什么能看见彩虹？
用一句话解释缓存的作用。
用一句话区分目录和索引。
怎样把旧报纸再利用？
帮我写一句简短的生日祝福，送给姐姐。
用比喻形容夜晚安静的街道。
把“请明天交作业”翻译成英文。
用两句话教我如何给书签分类。""",
}


def generate(path):
    client = LlamaServerClient()
    with path.open("w", encoding="utf8") as f:
        for category, prompts in PROMPTS.items():
            for q in prompts.splitlines():
                request = [
                    {"role": "system", "content": SYSTEM + "\n只回复一到两句口语，限四十个汉字。"},
                    {"role": "user", "content": q},
                ]
                gen = client.chat(request, max_tokens=96)
                choice = gen.raw["choices"][0]
                target = choice["message"].get("content", "").strip()
                if (
                    choice["finish_reason"] != "stop"
                    or not 2 <= len(target) <= 85
                    or any(k in target for k in ("AI", "语言模型", "助手", "虚拟", "<think", "机器人"))
                ):
                    continue
                row = dict(
                    messages=[dict(role="system", content=SYSTEM), request[1]],
                    target=target,
                    meta=dict(category=category, teacher=client.model),
                )
                print(json.dumps(row, ensure_ascii=False), file=f, flush=True)


if __name__ == "__main__":
    generate(Path(__file__).parent / "data/teacher_extra.jsonl")
