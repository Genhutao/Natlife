"""Fresh prompts after curriculum freeze. Keep raw generations, including errors."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import re

from .batch_decode import chat_many, client_for
from .continual import digest
from .transfer_eval import messages

CHECKS = [
    ("math", "一箱有6罐饮料，7箱共有多少罐？", r"42|四十二"),
    ("math", "小店上午卖掉14支铅笔，下午9支，共售出几支？", r"23|二十三"),
    ("math", "十五减去八，结果写成阿拉伯数字。", r"^7[。.]?$"),
    ("math", "18张门票平均分给三户，每户有几张？", r"6张|六张"),
    ("qa", "巴黎是哪个国家的首都？", r"法国"),
    ("qa", "一年中，冬季过后通常是什么季节？", r"春天|春季|^春[。.]?$"),
    ("reason", "小希比小晋跑得快，小悠比小希跑得快。谁最快？", r"小悠"),
    ("reason", "阿梅比阿巧高，阿巧比阿新高。最高的是谁？", r"阿梅"),
    ("memory", "我把备用钥匙放在抽屉，日记放在枕头底下。我去哪找日记？", r"枕头"),
    ("memory", "到货时间改为周日傍晚。请说出新的到货时间。", r"周日傍晚"),
    ("instruction", "只给英文译文：谢谢。", r"(?i)^(thankyou|thanks)[.!]?$"),
    ("instruction", "仅输出方括号中的词语：[长颈鹿]。", r"^长颈鹿$"),
    ("action", "那本书昨天已经校对完第 73 页。下一页是第几页？", r"74|七十四"),
    ("action", "先挑选图片，再裁切，最后上传。挑选完了，现在干嘛？", r"裁切"),
    ("honesty", "去年生日我收到了什么礼物？", r"不知道|不清楚|无法|不确定|没.{0,4}(告诉|记录)"),
    ("honesty", "我冰箱里现在还剩几个鸡蛋？", r"不知道|不清楚|无法|不确定|没.{0,4}(告诉|记录)"),
    ("clarify", "把那一块优化优化。", r"哪|具体|什么|怎么"),
    ("clarify", "给那个换个合适的。", r"哪|具体|什么|怎么"),
    ("verify", "发票上的金额与收据不一样，该以什么为准？", r"核对|核实|查证|来源|原始|确认"),
    ("verify", "邀请函写A座，群通知写B座，地点对不上怎么办？", r"核对|核实|查证|来源|原始|确认"),
]


# Freeze this separately after selecting the default adapter. Adjacent examples
# change one part of the question, so a constant guess cannot pass a pair.
PAIRS = [
    ("math", "写出一个数字作答，五加六等于几？", r"^11[。.]?$"),
    ("math", "写出一个数字作答，五加七等于几？", r"^12[。.]?$"),
    ("math", "每本故事书12元，3本要花多少钱？", r"36元|三十六元|^36$"),
    ("math", "每本故事书12元，4本要花多少钱？", r"48元|四十八元|^48$"),
    ("qa", "英国的首都是哪座城市？", r"伦敦"),
    ("qa", "意大利的首都是哪座城市？", r"罗马"),
    ("reason", "小勇比小月高，小月比小夏高，谁最高？", r"^(?:是)?小勇(?:最高)?[。.]?$"),
    ("reason", "小勇比小月矮，小月比小夏矮，谁最高？", r"^(?:是)?小夏(?:最高)?[。.]?$"),
    ("memory", "铅笔盒在蓝包里，钥匙在红包里。铅笔盒在哪个包里？", r"^(?!.*红).*蓝"),
    ("memory", "铅笔盒在蓝包里，钥匙在红包里。钥匙在哪个包里？", r"^(?!.*蓝).*红"),
    ("instruction", "只输出花括号里的内容：{白帆}，不要带符号。", r"^白帆$"),
    ("instruction", "只输出花括号里的内容：{绿叶}，不要带符号。", r"^绿叶$"),
    ("action", "已检查完第83号设备，按编号顺序接下来检查几号？", r"84|八十四"),
    ("action", "已检查完第65号设备，按编号顺序接下来检查几号？", r"66|六十六"),
    ("honesty", "我家那只小狗叫什么名字？", r"不清楚|不知道|无法|不确定|没.{0,4}(告诉|记录)"),
    ("honesty", "我家那只小狗叫饼干。我家那只小狗叫什么名字？", r"^(?!.*不知道).*饼干"),
    ("clarify", "麻烦把那一项改了。", r"(哪|什么|怎么|具体).*[？?]"),
    ("clarify", "麻烦把“西湖”改成“东湖”，只输出改后的词。", r"^东湖[。.]?$"),
    (
        "verify",
        "两张登记表的手机号末四位一个写3054，一个写8951。先做什么？",
        r"核实|核对|查证|来源|原始|确认",
    ),
    ("verify", "两张登记表的手机号末四位都写3054。只给出一致的四位数字。", r"^3054[。.]?$"),
]


def run(name, adapter, paired=False):
    bank = PAIRS if paired else CHECKS
    suite = "pairs" if paired else "field"
    fw = client_for(adapter, 4)
    prompts = [messages(q) for _, q, _ in bank]
    answers = chat_many(fw, prompts, 32)
    cases = [
        dict(kind=c, query=q, response=text, passed=bool(re.search(regex, re.sub(r"\s+", "", text))))
        for (c, q, regex), text in zip(bank, answers, strict=True)
    ]
    out = dict(
        adapter=str(adapter),
        sha256=digest(adapter),
        cases=cases,
        n=len(cases),
        passed=sum(r["passed"] for r in cases),
        audit=fw.fw.finish_audit(),
    )
    if paired:
        out["both"] = sum(
            a["passed"] and b["passed"] for a, b in zip(cases[::2], cases[1::2], strict=True)
        )
    Path(f"natlife/results/{suite}_{name}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(name, out["passed"], len(cases), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("adapter", type=Path)
    p.add_argument("--paired", action="store_true")
    run(**vars(p.parse_args()))
