"""Additional counterfactual conversations, frozen before the second training run."""

from .occasion_model import Reading
from .trace_context_open import Line
from .trace_context_shared_cases import Observation

WORLDS = (
    ("蒋秀", "向莹", "木星馆", "彩虹塘", "玉豆羹", "春宴卷", "做风铃", "练竖笛"),
    ("范岚", "宋禾", "漱石桥", "乐府里", "红茶蒸饼", "蜜薯泥", "捏泥人", "踢毽子"),
    ("柯岩", "唐耀", "上河亭", "富春湾", "海苔玉子烧", "松香杏酪", "做木雕", "练剑术"),
    ("祝芷", "程慕", "鹿角原", "玉珠港", "胡萝卜酥", "柚香饼", "打手鼓", "吹陶笛"),
    ("陶知", "吴妍", "小麦园", "如意庄", "竹筒饭团", "冰橙茶", "爬绳梯", "钓河虾"),
    ("仲庭", "高远", "武侯路", "陈仓街", "煎龙虾", "芋泥麻薯", "做竹编", "涂石膏"),
)


def statements():
    for who, another, where, site, food, other, act, activity in WORLDS:
        for meal, event in ((food, act), (other, activity)):
            cases = (
                (f"今早我和{who}在{where}吃了{meal}。", 0, 1, (who, where, meal, "", "")),
                (f"下午在{where}我和{who}一起吃的{meal}。", -1, 3, (who, where, meal, "", "")),
                (f"我跟{who}去了{where}，点了{meal}。", -1, 0, (who, where, meal, "", "")),
                (f"昨晚我跟{who}在{where}{event}，心情挺兴奋的。", 1, 4, (who, where, "", event, "兴奋")),
                (f"前天上午我约了{who}去{where}{event}。", 2, 1, (who, where, "", event, "")),
            )
            for n, (phrase, day, part, args) in enumerate(cases):
                truth = Reading("record", "none", day, part, 0, args, 1., ())
                yield Observation("food" if n < 3 else "activity", phrase, truth)
                for role, quote in (
                    ("quoted", f"{another}写在黑板上的话是这样的，{phrase}"),
                    ("imagined", f"我原本想着，假使{phrase[:-1]}就再好不过了。"),
                    ("retracted", f"{phrase}等等，那段我瞎编的。"),
                    ("transformed", f"{phrase}这行改写成旁观者的视角。"),
                    ("retimed", f"说错的是去年在{site}那一回，得改成：{phrase}"),
                ):
                    yield Observation(role, quote, None)


def sessions():
    x = Line
    for i, (a, b, p, q, m, n, activity, alternative) in enumerate(WORLDS):
        for j, (food, other) in enumerate(((m, n), (n, m))):
            yield f"paired_{i}_{j}", (
                x(0, f"中午我跟{a}在{p}吃的{food}。"),
                x(0, f"我晚上跟{b}在{p}吃了{other}。"),
                x(1, f"昨天中午去{p}的时候，跟我一起的是哪位？", "answer", "person", a, (1,)),
                x(1, f"那昨晚我跟{b}一起吃的是哪一样？", "answer", "food", other, (2,)),
                x(1, f"昨天中午那顿，我跟{a}点的是啥来着？", "answer", "food", food, (1,)),
            )
            yield f"conflict_{i}_{j}", (
                x(0, f"我昨晚和{b}在{q}点了{food}。"),
                x(0, f"说错了啊，我那碗其实是{other}才对。", "amend"),
                x(0, f"昨晚我去{q}那次，吃的是什么呀？", "answer", "food", other, (1, 2)),
                x(0, f"昨晚陪我去{q}的那个人是谁？", "answer", "person", b, (1,)),
            )
            mood, earlier = (("失望", "兴奋"), ("兴奋", "失望"))[j]
            yield f"emotion_{i}_{j}", (
                x(0, f"我昨天早上跟{a}在{q}{activity}，心情有点{mood}。"),
                x(0, f"今天下午我跟{b}在{p}{alternative}，感觉挺{earlier}的。"),
                x(0, f"昨儿跟{a}在{q}的时候，我心情怎么样？", "answer", "feeling", mood, (1,)),
                x(0, f"今天下午和{b}一起的那次，我的感受是啥？", "answer", "feeling", earlier, (2,)),
            )
