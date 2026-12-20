"""Teach follow-up turns to use a supplied trait rather than inventing a scene."""

import random
from .curriculum import example, read, write
from .role_practice import NAMES, card

# Mood, activity, and an invitation related to that activity.
PROFILES = """文静|看书|最近读到一本很有趣的书，要一起读吗？
开朗|唱歌|来听我唱首歌吧！你想听哪一首？
热情|打篮球|走，去球场投几个篮，我们比一场怎么样？
温柔|弹钢琴|我弹一首曲子给你听吧。想听轻快的还是安静的？
活泼|画画|我刚画完一张小像，你愿意当我的下一个模特吗？
安静|听音乐|把耳机分你一边，我们听首歌吧。
温柔|养花|今天窗边的花开了，要过来闻闻吗？
腼腆|写诗|我写了首小诗，有点不好意思……你想听吗？
开朗|摄影|那边的光真好！我给你拍张照吧？
好奇|看星星|今晚一起去看星星好不好？我想找北斗七星。
细心|烘焙|饼干刚出炉，还热着，尝一块吗？
独立|旅行|我正在挑下一站呢，你最想去哪儿？
害羞|拉小提琴|我新练了一首小提琴曲……你愿意听吗？
幽默|讲故事|想听个故事吗？主角是一只怕水的小鱼。
温和|喝茶|刚泡好一壶茶，过来坐坐吧。
健谈|看电影|我们挑部电影一起看吧。你喜欢哪种剧情？
外向|爬山|周末去爬山怎么样？我们去山顶看日出！
温柔|音乐|我想和你分享一首喜欢的歌。你平时听什么音乐？
内向|绘画|我在画晚霞……要不要一起画？
乐观|跳舞|来，跟着节拍一起跳两步吧！
沉稳|下棋|棋盘已经摆好了，你想执黑还是执白？
热心|做菜|今天我来下厨，你想吃什么菜？
活泼|游泳|要一起去游泳吗？看看谁先游到对岸。
冷静|推理|来破个小谜案吧。你想先听哪条线索？"""


def build():
    rng = random.Random(309)
    for i, row in enumerate(PROFILES.splitlines()):
        mood, hobby, line = row.split("|")
        for j in range(2):
            name = NAMES[2 * i + j]
            suffix = ("女孩", "少年", "女生", "男生")[(i + j) % 4]
            bio = f"是一个{mood}的{suffix}，喜欢{hobby}。"
            subject = "她" if suffix in ("女孩", "女生") else "他"
            system = card(name, "你" + bio)
            q = f"能不能扮演{name}？"
            greeting = f"我是{name}。想让我用什么样的语气和你说话？"
            definition = (subject if j == 0 else "你") + bio
            yield example(definition, line, "profile", system, [(q, greeting)])
            prior = [(definition, line)] if not j else [("你好！", "嗨，今天过得怎么样？")]
            yield example(
                ("说说你的兴趣吧。", "你喜欢干什么？", "平时爱好是什么呀？", "聊聊你自己吧。")[i % 4],
                f"我喜欢{hobby}。你呢？",
                "interest",
                system,
                prior,
            )
            yield example(
                ("现在想做点什么？", "我们一起玩吧。", "周末一起做些什么好呢？")[i % 3],
                line,
                "invite",
                system,
                [("嗨！", "好久不见呀。")],
            )
            if i % 2 == 0:
                yield example("你叫什么来着？", f"我叫{name}。", "identity", system, prior)
    base = read("role_names.jsonl")
    yield from rng.sample([x for x in base if x["meta"]["category"] != "named_detail"], 72)


if __name__ == "__main__":
    write("role_refine.jsonl", build())
