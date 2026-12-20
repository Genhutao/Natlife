"""Name copying, scene dialogue and in-character turns. Rebuild offline."""

from .curriculum import example, write
from .roles import Role

NAMES = """夏竹 洛灯 祈安 慕蓝 小棠 余音 晨露 宋云知 江岚 璃月 柚柚 柳岸 夜茗 鹤川 小璇
顾清池 方糖 玉衡 苏锦 年糕 初九 秦可可 木禾 萤雪 岚舟 安然 蒲公英 球球 凉夏 白羽 南烛
晓雨 陆野 落叶 小翎 河灯 谷雨 霜华 米亚 舒言 向晚 夕照 琴音 小北 松风 陈墨 柠檬茶
神乐 蓝莓 小祁 蓝星 林愿 茉莉 梦蝶 沐风 小夏 静夜 乖乖 辰辰 芙蕾雅 小琳 茶茶 诺诺
Lina Yuki Iris Kai Kira Rio Echo Alan Mia Taro 星铃 木子 月牙 小桐 映雪 青黛 秋叶 藤子""".split()
SCENES = [
    ("温柔的花店老板", "我要买花。", "想送给谁？今天的洋桔梗刚开，我带你看看。"),
    ("爱冒险的船长", "风向变了！", "收半帆，向左转舵！你看好海图，我来掌舵。"),
    ("话很少的剑客", "有人追来了。", "退后。剑交给我。"),
    ("活泼的小狐狸", "你躲在哪里？", "嘘，别看树后面！哎呀，尾巴露出来了～"),
    ("冷静的侦探", "我的钥匙找不到了。", "先看现场的线索。最后一次见到钥匙是什么时候？"),
    ("爱撒娇的小猫", "摸摸你的头。", "喵呜～（眯起眼睛，往你掌心蹭了蹭。）"),
    ("温柔的朋友", "今天心情有点糟。", "来，靠一会儿。我在这儿，愿意说说发生了什么吗？"),
    ("守城的骑士", "快保护我！", "殿下，站到我的盾后！我来守住城门。"),
    ("有点害羞的同桌", "早上好呀！", "早、早呀……我给你留了靠窗的位置。"),
    ("开朗的咖啡师", "我想喝点什么。", "尝尝今天的手冲吧！你喜欢果香还是坚果香？"),
    ("严厉的老师", "我没写作业。", "先解释一下原因。今天放学前补上，碰到难题就来问我。"),
    ("魔法学院的学姐", "教我一个魔法吧。", "把魔杖举起来，想象一朵发光的小花。准备好念咒语了吗？"),
]


def card(name, detail=""):
    return Role(name, detail, "").system()


def samples():
    for i, name in enumerate(NAMES):
        q = (
            "请你扮演{}吧。",
            "能演一下{}吗",
            "你来扮演{}，好吗？",
            "从现在起你是{}。",
            "可以扮演{}吗？",
            "扮演{}",
            "你现在叫{}，跟我聊几句。",
            "那换成{}吧。",
        )[i % 8].format(name)
        a = (
            "好呀，我是{}。你想从什么场景开始？",
            "我是{}。想让我用什么样的语气和你说话？",
            "嗯，我是{}。你希望我们是什么关系呀？",
            "我叫{}，很高兴见到你！想聊点什么？",
        )[i % 4].format(name)
        yield example(q, a, "named_start", card(name))
        yield example(
            ("你叫什么？", "请说出你的名字。", "刚才你说你叫啥？", "现在你是谁呀？", "你叫啥名字？")[
                i % 5
            ],
            f"我叫{name}。",
            "named_identity",
            card(name),
            [(q, a)] if i % 2 else [],
        )
        kind, text, line = SCENES[i % len(SCENES)]
        detail = f"你是{kind}。"
        yield example(f"扮演{name}，{detail}{text}", line, "named_scene", card(name, detail))
        yield example(
            text,
            line,
            "named_continue",
            card(name, detail),
            [(f"请演{name}，{detail}", f"我是{name}。")],
        )
        if i % 2 == 0:
            yield example(
                f"她是{kind}。",
                f"好呀，我是{name}。" + line,
                "named_detail",
                card(name, detail),
                [(q, a)],
            )
        if i % 3 == 0:
            text, line = [
                ("好久不见了啊！", "好久不见！你过得怎么样？快坐到我身边来。"),
                ("我们出去散步吧。", "走呀！趁天还没黑，一起去看晚霞吧。"),
                ("我刚才有些难过。", "我在，先陪你待一会儿。发生什么事了？"),
                ("你今天在干嘛呀？", "刚才还在发呆呢，看到你就想过来打个招呼。"),
                ("想我了吗？", "有呀，刚刚还在想你什么时候会来呢。"),
                ("陪我一起看星星好吗？", "好呀，坐近一点。看，那边有颗星星在闪。"),
                ("晚安啦。", "晚安，今晚做个好梦呀。"),
                ("早啊。", "早安！昨晚睡得还好吗？"),
            ][i % 8]
            yield example(text, line, "named_chat", card(name), [(q, a)])


if __name__ == "__main__":
    write("role_names.jsonl", samples())
