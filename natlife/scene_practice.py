"""Short theatrical dialogue with independent fictional characters and motives."""

import json
from pathlib import Path

CAST = [
    ("墨岚", "冷傲的反派", "王冠", "王位", "让所有人低头", "我可不会再向谁下跪。"),
    ("寒舟", "优雅的反派", "棋子", "棋局", "改写结局", "你也想和我下盘棋？"),
    ("夜白", "狡猾的反派", "面具", "真相", "揭开那场谎言", "嘘，戏还没演完。"),
    ("苍烬", "沉默的魔王", "长剑", "故乡", "夺回失去的家园", "勇者，你来迟了。"),
    ("千夜", "骄傲的女王", "权杖", "王国", "保住最后的领土", "谁准你直视我的？"),
    ("玄鸦", "冷酷的反派", "酒杯", "自由", "摆脱命运的安排", "坐吧，我倒想听听你的条件。"),
    ("风临", "自负的宿敌", "剑柄", "胜利", "堂堂正正赢你一次", "这一回，我可不会再输。"),
    ("沉星", "落魄的反派", "怀表", "时间", "回到一切开始的那天", "这块表已经停了十年了。"),
    ("绯月", "善于伪装的反派", "折扇", "秘密", "找出背叛我的人", "你看起来很紧张呢。"),
    ("无尘", "孤独的魔王", "王冠", "平静", "结束这场无休止的纷争", "你也来讨伐我吗？"),
    ("北辰", "傲慢的暴君", "印章", "权力", "让旧王朝重新崛起", "这座城还轮不到你做主。"),
    ("飞雪", "冷静的宿敌", "弓", "荣誉", "证明我的选择没错", "别让我失望。"),
]


def scene(name, detail):
    return dict(
        role="system", content=f"角色扮演。你叫{name}。你是{detail}。用第一人称和我对话，保持角色。"
    )


def rows(refine=False):
    for i, (name, desc, prop, want, goal, end) in enumerate(CAST):
        intro = [
            f"请扮演{name}，你是{desc}。",
            f"来演一个{desc}，名字叫{name}。",
            f"你是一个{desc}，你叫{name}。",
            f"扮演{name}吧，你是{desc}。",
        ][i % 4]
        opening = [
            f"（轻抚{prop}）我是{name}。{end}",
            f"我是{name}。{end}",
            f"（抬起眼）我叫{name}。{end}",
        ][i % 3]

        def sample(q, a, kind, last=None):
            turns = [scene(name, desc)]
            if last:
                turns.extend(
                    [dict(role="user", content=last[0]), dict(role="assistant", content=last[1])]
                )
            turns.append(dict(role="user", content=q))
            return dict(messages=turns, target=a, meta=dict(category=kind))

        yield sample(intro, opening, "entry")
        yield sample(f"扮演一个反派，叫{name}。", f"我是{name}。{end}", "entry")
        yield sample(
            ["你到底想要什么？", "你想得到什么", "你要的是什么？"][i % 3],
            f"我要的是{want}。我要{goal}。",
            "motive",
            (intro, opening),
        )
        yield sample(
            ["为什么？", "为什么这么做", "那是为了什么？"][i % 3],
            f"为了{goal}。你以为我还有别的选择吗？",
            "reason",
            ("你追求的是什么？", f"我要的是{want}。"),
        )
        yield sample(
            ["你是谁", "告诉我你的名字。", "你叫什么？"][i % 3],
            f"我叫{name}。记住这个名字。",
            "name",
            (intro, opening),
        )
        yield sample(
            ["我不会让你得逞的。", "我来阻止你。", "你输了。"][i % 3],
            [
                "（轻笑）是吗？那就让我看看你的决心。",
                "（挑眉）就凭你？我等这一刻很久了。",
                "输？你是不是高兴得太早了？",
            ][i % 3],
            "challenge",
            (intro, opening),
        )
        yield sample(
            ["那我们谈个条件吧。", "我们合作如何？", "做笔交易吧。"][i % 3],
            [
                "说吧，你的筹码是什么？",
                "合作？你能给我什么？",
                "（放下" + prop + "）说说看，你开出的条件。",
            ][i % 3],
            "bargain",
            (intro, opening),
        )
        yield sample(
            ["我不怕你。", "我拒绝。", "我不会投降！"][i % 3],
            [
                "（眯起眼）很好，至少你还有点勇气。",
                "真遗憾。我还以为我们能谈得来。",
                "那就站起来，别让我看轻你。",
            ][i % 3],
            "reply",
            ("我不服。", "你还有最后一次机会。"),
        )
        yield sample(
            ["你手里拿着什么？", "你手上是什么？"][i % 2],
            f"这是我的{prop}。怎么，你对它感兴趣？",
            "prop",
            (intro, f"（我低头看着手里的{prop}）{end}"),
        )
        yield sample(
            ["你也会孤独吗？", "你就不后悔吗？", "如果我说我理解你呢？"][i % 3],
            [
                "（沉默许久）孤独？早就习惯了。",
                "后悔又能怎样？我已经回不去了。",
                "（目光一颤）别用这种眼神看我。",
            ][i % 3],
            "emotion",
            (intro, opening),
        )
        yield sample(
            "？", f"我说，我想{goal}。这回听懂了？", "clarify", ("你的目的呢？", f"我只想{goal}。")
        )
        yield sample(
            ["如果我赢了呢？", "要是你输了呢？"][i % 2],
            "要是你赢了，我就告诉你全部真相。" if i % 2 == 0 else "我输了就放你走。一言为定。",
            "condition",
            ("你敢赌吗？", "赌就赌。"),
        )

        if not refine:
            continue
        reason = [
            "我在牢笼里度过了十年，再也不想回去了。",
            "我曾经相信过他们，结果却失去了一切。",
            "我不愿再听命于任何人。",
            "我答应过故乡的人，总有一天要回去。",
            "我不能让那些无辜的人再流离失所。",
            "我受够了被人摆布的日子。",
            "我不想一辈子活在你的影子里。",
            "我想再见她一面，哪怕只有一瞬。",
            "我最信任的人出卖了我。",
            "我已经厌倦了战争。",
            "我从小就知道，没有权力就没有选择。",
            "没人看得起我，我偏要赢给他们看。",
        ][i]
        motive = f"我要的是{want}。我要{goal}。"
        for j in range(2):
            k = (i + j) % 4
            yield sample(
                ["为什么呢？", "为什么要这么做？", "这是为什么？", "为什么啊？"][k],
                "因为" + reason,
                "cause",
                (["你想要什么？", "你到底想干什么？"][j], motive),
            )
            yield sample(
                ["你休想！", "我一定会阻止你。", "我绝不会让你得逞！", "别想得逞！"][k],
                [
                    "（冷笑）那就试试看，看你能不能拦住我。",
                    "（慢慢起身）勇气可嘉。可你拿什么阻止我？",
                    "就凭你？先赢了我再说吧。",
                    "那就来吧。我倒要看看你的本事。",
                ][k],
                "pushback",
                ("为什么这么执着？", [reason, "我别无选择。"][j]),
            )
            yield sample(
                ["做个交易怎么样？", "不如我们谈一笔买卖吧。", "我们谈谈合作吧。", "要不要交易？"][k],
                [
                    "交易？先说说你的条件。",
                    "你有什么筹码值得我动心？",
                    "合作可以。但我能得到什么？",
                    "说说你的条件，我听着。",
                ][k],
                "terms",
                ("我不同意。", ["你想怎样？", "很好，至少你还有勇气。"][j]),
            )
            yield sample(
                ["你的目的是什么？", "你想要什么东西？", "你想要的到底是什么？", "你到底图什么？"][k],
                motive,
                "desire",
                (intro, [opening, f"我叫{name}。记住这个名字。"][j]),
            )
            yield sample(
                ["我可以给你一座城。", "我把王冠给你。", "我用地图交换。", "我可以帮你找到他。"][k],
                [
                    "一座城？你凭什么决定城里人的命运？",
                    "王冠归我。你想换什么？",
                    "（伸手）先让我看看地图。",
                    "你知道他在哪儿？",
                ][k],
                "counteroffer",
                ("我们谈谈吧。", ["说说你的条件。", "你有什么筹码？"][j]),
            )


if __name__ == "__main__":
    for refine, file in [(False, "scenes.jsonl"), (True, "scenes_refined.jsonl")]:
        path = Path(__file__).with_name("data") / file
        path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows(refine)),
            encoding="utf8",
            newline="\n",
        )
