"""Second curriculum for the same reader, saved under an independent name."""

import argparse
import random
import re

import torch

from .event_salience_train import AUGMENT, _example, train
from .event_salience_v2 import CHECKPOINT_V2, EventSelectorV2, contextual_links


TRAIN_SEED = 892761

# Training-only lexical substitutions. Match once so inserted words do not trigger
# further changes. Entries are short semantic units, not query IDs or rankings.
OPTIONS = {
    "我要取回": "要去拿回|我打算找回|我现在想领回",
    "按最后确认的记录": "根据最终确认的行程|照最后的记录|从最后核对的情况看",
    "得去哪儿找": "我需要去哪里找|应当到哪里去|在哪能找到",
    "保管这件东西的人": "收管它的那个人|负责保管它的|代为看管这件东西的",
    "那人": "那个人|他|这个人",
    "最先": "头一个|最早|起先",
    "带着它去了": "带它到了|拿上它去过|带它去了",
    "什么地方": "哪个位置|哪儿|哪里",
    "层层转述中": "在几层转述里|在这些引述中|转述了这么多层",
    "最后被描述为持有那个想法的人": "真正有这个想法的|话里那个相信此事的人|最里面作出判断的那一位",
    "只给人名。": "我只想知道名字。|只回答姓名。|",
    "只说那个人原本相信": "只讲那人当时觉得|那个人起先认为|当事人以前相信",
    "别混入查证的结果": "别把后来确认的情况算上|不用管核实结果|先忽略实际位置",
    "实际核实的地点": "最后核查的真实地点|查证之后的实际位置|实物的真实所在",
    "把东西借出去": "把它外借|把物品借给别人|出借这件东西",
    "真正借到它": "实际借到的|借到了它|拿到了借的东西",
    "又把它还回去": "再还给原主|随后归还|后来还了它",
    "最后提到的那次": "最后一回|最后提及的事情里|至于末尾那次",
    "提出请求却没借成": "问过但没借来|想要借却没成功|请求借用却没拿到",
    "假如雨天计划": "若下雨时的预案|要是雨天安排|假设下雨的方案",
    "按原样执行": "照常实行|按原先说的去办|原封不动实施",
    "应该送到": "原定要送去|应该送往|要交到",
    "放下假设": "不说假设了|先搁置原来的设想|回到现实",
    "实际送到了": "最终送到|实际运到了|确切送达了",
    "天气改变之前": "天气变化前|天晴以前|还没变天时",
    "最初寄放处": "原本的存放处|一开始寄存的位置|原来的寄放地",
    "第一次真的挪动之后": "头一次搬过后|首次实际移动以后|第一次动过之后",
    "停在哪里": "到了哪儿|放到哪里|最后停在哪",
    "只按已经发生的变动": "只谈真的发生的变化|仅看确实的搬动|只算实际变动",
    "既然有人写错了": "说到写错那次|有人记错了|有一条笔误",
    "被作废的记录": "被划掉的记录|撤销了的记录|无效的记录",
    "写的是哪个地点": "填了哪个位置|当时写了哪里|记录的是哪儿",
    "收好后": "收拾好以后|整理后", "放进了": "塞入|存进了|收到了",
    "后来把": "又将|之后把", "装进": "塞进|放入|搁进",
    "现在就收在": "现在就藏在|眼下收在|目前放在",
    "顺手将": "顺便将|顺手把", "藏进了": "搁进了|藏在了",
    "后来收进": "又装进|后来放进", "塞到了": "塞进了|放在了",
    "负责保管": "替人保管|负责看管|照看着", "交给了": "交给|交由",
    "带着": "携带|拿着|带上", "出发了": "动身了|上路了",
    "先到了": "先到达了|起先去了", "先由": "由|起初请",
    "最后核对": "最后查证过|最终核实|最后查清",
    "连同手上的行李都到了": "和带着的行李都抵达了|和行李都去了|跟随身行李一起到了",
    "一直以为": "始终觉得|当时一直认为|原先相信",
    "转述道": "转告说|转述了", "在信里讲": "写信说|在信中提起",
    "在便条上写道": "留下字条称|在纸条上写着",
    "向我透露": "跟我讲|私下对我说",
    "管理员亲自核查后更正": "管理员查证后改正|管理员核实后更新|管理员亲自核对后纠正",
    "实物": "这件物品|东西", "现放在": "现在存放在|实际在",
    "一开始": "起初|事情刚开始|最早", "借给": "借予|出借给",
    "归还了": "还回去的是|交还了|还了",
    "由原主人亲手签收": "物主亲手收下|原主人签字确认|原来的主人已经签收",
    "并非没有问过": "其实问过|确实向对方打听过|也曾请求过",
    "只是始终没借到": "可还是没能借到|但最终没有借成|只可惜没借来",
    "本来寄放在": "一开始存放在|最初寄放在|本来存在",
    "如果明天下雨": "假如明天有雨|要是明天下起雨来|若明日下雨",
    "这只是预案": "不过这是个计划|这只是假设|仅仅是预案",
    "后来天气晴朗": "后来放晴了|第二天天气很好|后来没下雨",
    "并未执行雨天的计划": "就没按雨天预案行事|所以下雨的计划没落实|雨天的安排没有执行",
    "其实把": "实际将|最后把", "送到了": "运到了|送去了",
    "我记得": "我印象中|记得", "第一次更新": "首次变更|第一次调整|头一回更新",
    "从原处搬到了": "从原地移到|从原来位置搬到|从原地挪去了",
    "随后确认笔误": "后来证实是笔误|马上发现记错了|事后查明确实写错",
    "划掉了这一条": "已作废|这行被划掉了|于是这一条被删除了",
    "第二次确实搬动了": "第二回移动了|又一次真的挪动了|第二次挪动了",
    "改放到": "改存到|移去了|换到",
}
for original, replacement in AUGMENT:
    OPTIONS.setdefault(original, replacement)
PATTERN = re.compile("|".join(map(re.escape, sorted(OPTIONS, key=len, reverse=True))))


def _distort(s, rng, wording):
    if not s or rng.random() < 0.27:
        return s

    def substitute(m):
        source = m.group()
        phrase = wording[source] if rng.random() < 0.85 else source
        # Erase locally inside the phrase only. Dropping arbitrary characters
        # from the whole line can destroy a shared name and its evidence chain.
        if len(phrase) >= 3 and rng.random() < 0.12:
            start = rng.randrange(len(phrase))
            phrase = phrase[:start] + phrase[start + rng.randint(1, 2):]
        return phrase

    return PATTERN.sub(substitute, s)


def example(serial, rng: random.Random):
    # Reuse one style across competing stories. Shared syntax alone is a poor clue.
    wording = {k: rng.choice(v.split("|")) for k, v in OPTIONS.items()}
    return _example(serial, rng, seed=TRAIN_SEED, vary=lambda s, r: _distort(s, r, wording))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", type=int, default=4000)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=5638)
    torch.set_num_interop_threads(1)
    train(
        sample=example, path=CHECKPOINT_V2, dropout=0.19, positive_weight=6.0,
        threshold=0.20, features_fn=contextual_links,
        format_version=EventSelectorV2.format_version, **vars(parser.parse_args()),
    )
