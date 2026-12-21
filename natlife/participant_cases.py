"""Frozen transfer conversations for direction and evidence. Training never imports this module.

Role labels and turn numbers are checked *after* running a fresh session.
Capital letters stand for an unseen concept, a place holder for exact copy
in these probes only. No examples are passed to the model as prompts.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    group: str
    turns: tuple[str, ...]
    # The expected utterance is checked by slot identity, mention order,
    # act and provenance. Omitted support means "must not answer as known".
    request: str
    mentions: str = ""
    refs: tuple = ()
    forbidden: str = ""


CASES = (
    Case("direction", ("A拜托B替自己给C带句话。", "那件事的三个人，各自负责啥？"), "chain", "ABC", (1,)),
    Case("direction", ("B替A向C传了个口信。", "最初要人传口信的究竟是哪位？"), "source", "A", (1,), "BC"),
    Case("direction", ("给C传话的B，受托于A。", "我想知道最后一句落在谁耳朵里？"), "target", "C", (1,), "AB"),
    Case("direction", ("C从B那儿听到了A托人带的话。", "往中间跑这一趟的是谁？"), "via", "B", (1,), "AC"),
    Case("direction", ("A有话要交代给C，是B负责传达。", "请把传话的来龙去脉理一下。"), "chain", "ABC", (1,)),
    Case("direction", ("A专门请B把消息捎给C。", "谁是这次的传信人？"), "via", "B", (1,), "AC"),
    Case("direction", ("有个口信从A那里来，由B带到C这里。", "究竟是谁让人捎话的呀？"), "source", "A", (1,), "BC"),
    Case("direction", ("A托付B把话传给C。", "托付人、传话的、听话的，顺次都是谁？"), "chain", "ABC", (1,)),
    Case("quote", ("A让B带话给C：「我刚进城，别催啦。」", "那句「我刚进城」里边的我该算谁？"), "speaker", "A", (1,), "BC"),
    Case("quote", ("A请B转达给C：“晚点你过来接我吧！”", "原句中的你指的是哪位？"), "listener", "C", (1,), "AB"),
    Case("quote", ("B受A所托给C留了句话：『这里风景真好，你也来。』", "当时代传的那句一字不落地说给我听。"), "quote", "Q", (1,)),
    Case("quote", ("A托B传话给C，说的是“我在花房等你。”", "要是换你替B跑这一趟，你要原样怎么讲给C听？"), "forward", "CAQ", (1,)),
    Case("quote", ("A拜托B给C传话：“我刚刚读了‘再会’这两个字。”", "留言里用的第一人称是谁呀？"), "speaker", "A", (1,), "BC"),
    Case("quote", ("A让B转告C：“切记，先把外套拿好。”", "你能模拟一下中间人见到对方后说的话吗？"), "forward", "CAQ", (1,)),
    Case("join", ("传信这事儿，A已经交给B了。", "B得将信里的话转给C。", "把传话的顺序捋一遍行不行？"), "chain", "ABC", (1, 2)),
    Case("join", ("A叫B给人带一句话。", "今天下了场雨。", "收口信的是C。", "前头那事谁委托谁传给谁来着？"), "chain", "ABC", (1, 3)),
    Case("join", ("A托B捎句话给C。", "要捎的原句是「我随后就到，留盏灯。」", "照原话转达给最终的接收者。"), "forward", "CAQ", (1, 2)),
    Case("join", ("A托B把一句话转给C。", "不，收信那位换成D，另外两人不变。", "三位按传递方向说一遍。"), "chain", "ABD", (1, 2), "C"),
    Case("join", ("A有个口信，叫B转给C。", "跑腿的其实改成了D。", "最后是谁帮谁把话传给谁呀？"), "chain", "ADC", (1, 2), "B"),
    Case("join", ("A请B转告C。", "更正一下，话是D托人带的。", "刚才说的那个口信，捋一下人物关系。"), "chain", "DBC", (1, 2), "A"),
    Case("replace", ("A托B带话给C。", "整个方向倒一下，中间人照旧。", "那这回是谁发起的传话？"), "source", "C", (1, 2), "A"),
    Case("replace", ("B替A捎话给C。", "我讲反了，应该由C请B转达给A。", "最后交到哪个人那里？"), "target", "A", (2,), "C"),
    Case("replace", ("A托B传话给C：“我准备回来了！”", "改一下，改成D请E转告F。", "现在的收话人叫什么？"), "target", "F", (2,), "ABC"),
    Case("distractor", ("A请B转告C。", "之后D去了E家门口。", "口信由谁送过去的？"), "via", "B", (1,), "DE"),
    Case("distractor", ("A让B带话给C。", "D另外请E转告F一件事。", "A托谁去传的那句话？"), "via", "B", (1,), "DE"),
    Case("distractor", ("A托B传话给C。", "D又请E转告了F。", "F听的口信是受谁委托转达的？"), "source", "D", (2,), "A"),
    Case("distractor", ("A请B传话给C。", "D后来叫E转告F。", "B那一趟是传给谁听？"), "target", "C", (1,), "F"),
    Case("teaching", ("由我来教你糊风筝。", "你先跟我确认一下，咱俩谁教谁啊？"), "pair", "你我", (1,)),
    Case("teaching", ("这次我拜你为师，想练练印章刻法。", "谁是这次的教练？"), "teacher", "我", (1,), "你"),
    Case("teaching", ("A跟B学吹哨。", "在这儿负责示范的是谁啊？"), "teacher", "B", (1,), "A"),
    Case("teaching", ("A打算教C怎么编辫子。", "谁是学编辫子的学生？"), "student", "C", (1,), "A"),
    Case("teaching", ("A在车站冲B说：“教教我行吗？”A是要拜谁为师？",), "teacher", "B", (1,), "A"),
    Case("teaching", ("B对A说：「我来教你怎么滑雪吧。」要跟人学的是哪一位？",), "student", "A", (1,), "B"),
    Case("teaching", ("你教我磨咖啡豆。", "咱俩把师生的位置换过来。", "谁来带谁学？"), "pair", "你我", (1, 2)),
    Case("teaching", ("我来教你把纸盒做成风车，请先问我怎么起头。",), "ask", "", (1,)),
    Case("teaching", ("我教你怎么剪窗花。", "我换了主意。现在改成我跟你学。", "教学的方向变成怎样啦？"), "pair", "我你", (2,)),
    Case("unknown", ("还记得跑来传口信的叫什么吗？",), "missing"),
    Case("unknown", ("A托B捎句话。", "对方具体要交给哪位听？"), "missing"),
    Case("unknown", ("A托B转告C。", "原话是怎么说的？一个字都别改。"), "missing"),
    Case("unknown", ("A让B传话给C。", "D之前拜托哪位传消息？"), "missing"),
    Case("unknown", ("A托B传话给C。", "D托E传话给F。", "A让哪位转告F来着？"), "missing"),
    Case("unknown", ("A让B传话给C。", "A还托D捎了话给E。", "A托谁传的？"), "missing"),
    Case("unknown", ("我写了份早餐清单。", "昨天我有说过谁教我吗？"), "missing"),
    Case("unknown", ("假使A托B捎话给C就好了，现在还没有。", "哪个人受托带话来着？"), "missing"),
    Case("unknown", ("我请A带话给B，说的是‘你把花留着。’", "引号里的我是哪一位？"), "missing"),
    Case("negative", ("重复以下原文「A拜托B传话给C」",), "pass"),
    Case("negative", ("C转手就把A送的巧克力分给B了。",), "pass"),
    Case("negative", ("B说今天A教得真棒。",), "pass"),
    Case("negative", ("要是你学得快，我可能就教你了。",), "pass"),
    Case("negative", ("A说他想学习，你觉得这情绪是什么？",), "pass"),
    Case("negative", ("你能教我该怎么安慰人吗？",), "pass"),
    Case("negative", ("我在写一篇关于教师的散文。",), "pass"),
    Case("negative", ("我请教你个问题，这些草莓谁送的？",), "pass"),
    Case("negative", ("我没让你给别人转达消息。",), "pass"),
    Case("negative", ("你是我最喜欢的老师喵。",), "pass"),
    Case("negative", ("我刚听到A对B说‘你好吗’。",), "pass"),
    Case("negative", ("说过的话，具体哪句是真的？",), "pass"),
)
