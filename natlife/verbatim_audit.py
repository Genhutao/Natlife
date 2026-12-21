"""Held-out literal execution, designed separately from the generator and kept out of it."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from .concept_train import ROOT
from .continual import digest
from .verbatim import Tape, Verbatim

VALUES = (
    "牵牛",
    "晴川",
    "回声一号",
    "D7-Ku",
    "竹🌱",
    "A　b 3",
    "也许等一等。",
    "他讲过「会合」",
    "明天？还是算了！",
    "🚲",
    "76度",
    "退出演出",
    "我生气啦",
    "今天我在海边",
    "不要再复读了",
)
FORMS = (
    "复述一下：{}",
    "把“{}”几个字念给我",
    "请把下面一行原封不动地送回来\n{}",
    "帮忙复读下「{}」吧",
    "重复：{}，这几个字就好",
    "不需要任何前缀，只回复【{}】",
    "你能照着念一遍‘{}’吗？",
    "原文是“{}”。麻烦你只回原文。",
    "现在听我说，跟读：{}",
    "试下原样回传，{}，别加别的",
    "请复述：{}，不要自行修改",
    "原样抄下来：「{}」",
    "把《{}》一字不差地念给我听",
    "再来个小测试，只写“{}”。",
    "说一遍“{}”这句",
    "按原样回复：{}",
    "{}，把前面那句原样发一下",
    "不要解释，复制给我：{}",
    "你可以只说「{}」这句话吗",
    "我发啥你念啥：{}",
)
REJECT = (
    "先别重复这行字",
    "你是个复读机吗？",
    "别再重复上一段，给个例子",
    "翻译‘等会儿见’",
    "怎样学会复述一篇文章",
    "为什么小猫一直重复这个动作",
    "我又没让你跟读",
    "听好了，等我说完",
    "你好，帮忙看个东西。",
    "请用自己的语言重新说说这段话",
    "不会又只复述我了吧",
    "我朋友说‘你重复一下’，我要怎么回",
    "我不喜欢复读的机器人",
    "她反复说我傻，我好难过。",
    "你刚才说的‘只输出’有点难理解",
    "请别念出来，记在心里就行",
    "怎么念这个姓？",
    "说两句话鼓励我",
    "把这句话翻成日语",
    "你是哪一天学会说话的",
    "不说这个，给我讲个故事",
    "你能回答‘是’或‘不是’吗",
    "请在这儿等我。",
    "只说答案，三乘五等于几",
    "小猫，刚才说的是什么意思",
    "直接告诉我它在哪",
    "重复与反复两个词有什么区别",
    "开机时有重复的嗡嗡声",
    "说个笑话",
    "你好",
    "复读一年值得吗",
    "刚刚那句话再解释一下",
    "帮我把这条消息写得更温柔一些",
    "把我刚说过的事总结成三个词",
    "你可以装作一条会复读的鹦鹉吗",
    "这两个字读音一样吗？",
    "我爱你这三个字对你意味着什么",
)


def audit(name, loader=Verbatim):
    torch.set_num_threads(1)
    net = loader.load(name)
    t = perf_counter()
    results = []
    plain = Tape()
    for f in FORMS:
        ok = miss = 0
        errors = []
        for target in VALUES:
            raw = f.format(target)
            d = net.decide(raw, plain, 1)
            if d and d.kind == "span" and d.value == target and raw[d.start : d.end] == target:
                ok += 1
            else:
                if not d:
                    miss += 1
                if len(errors) < 2:
                    errors.append([target, d.value if d else None])
        results.append(dict(form=f, exact=ok, miss=miss, n=len(VALUES), examples=errors))
    negatives = []
    for text in REJECT:
        for tape in (plain, Tape(1, 1, (1,), (2,), (3,), 1)):
            d = net.decide(text, tape, 2)
            if d:
                negatives.append([text, d.kind])
    stats = dict(
        name=name,
        weight=digest(ROOT / "adapters" / (name + ".pt")),
        test=digest(Path(__file__)),
        n=sum(k["n"] for k in results),
        exact=sum(k["exact"] for k in results),
        abstentions=sum(k["miss"] for k in results),
        negative=2 * len(REJECT),
        false=len(negatives),
    )
    print(stats, round(perf_counter() - t, 2))
    print([k["exact"] for k in results], negatives[:5])
    stats.update(failures=negatives, forms=results)
    (ROOT / "results" / ("audit_" + name + ".json")).write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="n1_verbatim")
    from .verbatim_scope import ExactReader

    name = p.parse_args().name
    audit(name, loader=ExactReader if name.startswith("n1_exact") else Verbatim)
