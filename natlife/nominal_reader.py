"""Synthetic possessives, oral search cues and non-factual contrasts for GrowthEncoder."""

import argparse
import importlib

import torch

from . import clue_lessons, growth_lessons, sprout_lessons, terse_lessons
from .concept_train import ROOT
from .growth_language import EDGES, QUESTIONS, WIDTH
from .sprout_train import train
from .timeline import symbols


BASE = "n1_sprout_clues"
NAME = "n1_sprout_nominal"
NOUNS = {
    "个": "背包 钱包 钥匙扣 笔袋 帽子 书包 卡包 相机 夹子 收音机 证件套 保温瓶 门铃 削笔器",
    "把": "雨伞 剪刀 尺子 梳子 螺丝刀 钥匙 小刀 折扇 藤椅",
    "张": "工作证 书签 照片 门禁卡 贺卡 车票 纸条 便签 明信片 地铁卡",
    "条": "手链 围巾 皮带 项链 充电线 跳绳 毛巾 丝巾",
    "只": "耳机 钢笔 杯子 小熊 闹钟 皮箱 苹果 小猫 玩具熊",
    "件": "衣服 外套 毛衣 背心 夹克 风衣 雨衣 快递",
    "块": "橡皮 肥皂 毛巾 旧电池 怀表 秒表 巧克力 磁铁",
    "本": "笔记本 作业本 说明书 相册 小说 画册 日历 练习册",
    "支": "圆珠笔 画笔 水彩笔 铅笔 毛笔 口红 笛子",
    "台": "投影仪 电脑 录音机 笔记本电脑 摄像机 无人机 扫描仪",
}
OWNERS = "我 我 我 我 你 他 她 我们 咱们 大家 妈妈 爸爸 姐姐 哥哥 同桌 老师 小李 阿姨".split()
COLORS = "红 蓝 黑 白 银色 金色 绿色 旧 透明 灰色 小 大".split()
HEAD = "对了，|哎，|想问下，|帮我想想，|你还记不记得|你知道|请问|顺便问问，|我想知道|谁记得|麻烦告诉我，|想起来了没，||||||||"
END = "？|？|？|呢？|呀？|啊？|来着？|来着|呢|啊|呀||"
REQUESTS = {
    "original": "X原先在哪|X最早搁在哪儿|X头一回放什么地方了|X一开始放哪|X最初是在什么地方|X起先摆在哪|最早我把X放哪了|X搬动之前在哪里",
    "keeper": "X谁拿着|X归谁管|X在谁手里|X是交给谁了|我把X托给谁保管了|谁收着X|X给谁看着了|我要找谁拿X",
    "direct": "X放在哪个盒子里|X装在什么里面|X收进了哪个箱子|我拿什么装的X|X在什么容器里|X装进了什么|我把X放进哪个包了",
    "kind": "X是哪一种|X分到哪一类|X算哪种东西|X属于哪一类|X是哪类的|X属于什么种类",
    "purpose": "X有啥用|X是拿来干嘛的|X能用来做什么|X是干什么用的|X能派上什么用场|X的用途是什么",
    "property": "X有什么特点|X哪里不一样|X是什么样的|X有什么特别的|X有啥特征|X最明显的特点是什么",
}
STATEMENTS = {
    "container": "X在Y里|X装在Y里|我把X放进Y了|X被收进了Y|我将X塞进了Y|X在Y里面|X收在Y里",
    "located": "X在Y|X搁在Y|X现在在Y|X被挪到了Y|我把X放在Y|X刚移到Y|X就在Y那边|X放在Y",
    "carrier": "X在Y手上|我把X交给了Y|X归Y保管|Y拿着X|X给Y拿去了",
    "type": "X属于Y|X是一种Y", "trait": "X的特点是Y|X有个特点，Y", "use": "X能用来Y|X用来Y",
}
NEGATIVE = (
    "我也不知道X在哪|我没问X在哪|别问我X搁哪儿了|你没告诉我X放在哪|没人问过X在哪儿|"
    "我刚想问X在哪，后来找到了|小吴刚才问我X在哪|她问过我把X放哪里了|我没说X在Z|"
    "要是X在Z就好了|假设我把X放在Z|X可能在Z|我不确定X是不是在Z|别把X放在Z|"
    "X还在Z吗|X是不是在Z|你见过X吗|你喜欢X吗|X好用吗|X多少钱|X是谁的|X坏了吗|"
    "我准备给X换个地方|我想买个新的X|X不见了，我有点着急|X在不在|X你拿走了吗|"
    "这不是X|我只是随口说说X|X要怎么修|哪里可以买到X|哪种牌子的X更好|"
    "我怎么知道X在哪儿|我不想知道X放哪|我知道X在哪|X怎么找都没找到|你觉得X怎么样"
)


def _pick(r, spec):
    return r.choice(spec.split("|"))


def _token_count(s):
    return sum(1 for _ in symbols(s))


def _name(r):
    counter = r.choice(list(NOUNS))
    x = r.choice(NOUNS[counter].split())
    if r.random() < 0.18:
        x = r.choice(COLORS) + x
    if r.random() < 0.33:
        counter, x = "个", sprout_lessons.word(r)
    owner = r.choice(OWNERS)
    p = r.random()
    if p < 0.34:
        modifier = owner + "的"
    elif p < 0.56:
        modifier = _pick(r, "我|你|他|她|咱们|我家|") + r.choice("这那") + counter
    elif p < 0.67:
        modifier = _pick(r, "我的|你的|我家|我们家的|咱家的|我的那" + counter)
    elif p < 0.75:
        modifier = _pick(r, "我|你|他|她|咱们")
    elif p < 0.83:
        modifier = _pick(r, "我刚才说的|我提过的|刚才那个|前面说的|之前提到的|你说的")
    else:
        modifier = ""
    return x, modifier


def _search(r):
    tail = _pick(r, "哪|哪儿|哪里|哪儿了|哪里了|什么地方|哪了|哪个位置")
    form = r.random()
    if form < 0.40:
        return "X" + _pick(r, "在|在|在|现在在|到底在|这会儿在|跑到|去|上|放在|搁在|待在") + tail
    if form < 0.72:
        agent = _pick(r, "我把|我把|我刚才把|我刚把|你把|你们把|他把|她把|咱把|谁把|把|我给|")
        return agent + "X" + _pick(r, "放|搁|搁|落|藏|收|放在|搁在|挪到|放到|搁到|放去|摆在") + tail
    if form < 0.88:
        return "X" + _pick(r, "我放|我搁|我给放|被我放|我刚放|你搁|是放|让我搁|收|放|藏|搁") + tail
    return _pick(r, "去哪儿找X|上哪能找着X|从哪能找到X|我去哪里拿X|我要找X，去哪里|哪儿能拿到X|X的地方你还记得吗|X放的位置在哪")


def _fill(template, x, y, modifier, z, *, act, heat=False):
    # Mark offsets while rendering, so modifiers and distracting mentions stay untagged.
    text, spans = "", [(), ()]
    for c in template:
        if c == "X":
            text += modifier
        if c in "XY":
            word = x if c == "X" else y
            if act != "plain":
                spans[int(c == "Y")] = (len(text), len(text) + len(word))
            text += word
        else:
            text += z if c == "Z" else c
    return text, act, spans, heat


def nominal(r):
    while True:
        x, modifier = _name(r)
        # Reserve the triggering object for the diagnostic rather than drilling it.
        if "手表" not in x and 0 < _token_count(x) <= WIDTH:
            break
    p = r.random()
    y, heat = "", False
    if p < 0.47:
        act, form = "where", _search(r)
    elif p < 0.63:
        act = r.choice(list(REQUESTS))
        form = _pick(r, REQUESTS[act])
    elif p < 0.78:
        act = r.choice(["container", "container", "located", "located", *EDGES])
        form = _pick(r, STATEMENTS[act])
        y = sprout_lessons.target(r, act)
        if x == y or not 0 < _token_count(y) <= WIDTH:
            return nominal(r)
        heat = r.random() < 0.14
    else:
        act, form = "plain", _pick(r, NEGATIVE)
    z = r.choice("书桌旁 客厅 窗边 后院 办公室 教室门口 床底 走廊".split())
    if act in QUESTIONS:
        head = _pick(r, HEAD) if r.random() < 0.53 else ""
        if r.random() < 0.06:
            head = _pick(r, "先不说Z，|别管Z了，|不问Z了，")
            z = r.choice("手机 画笔 车票 地图 照片 水杯".split())
        form = head + form + _pick(r, END)
    else:
        form = ("一定要记住，" if heat else "") + form + _pick(r, "。|。||啊|呢|！")
    return _fill(form, x, y, modifier, z, act=act, heat=heat)


def sample(r):
    p = r.random()
    if p < 0.48:
        return nominal(r)
    if p < 0.70:
        return clue_lessons.sample(r)
    if p < 0.85:
        return sprout_lessons.sample(r)
    if p < 0.92:
        return terse_lessons.sample(r)
    return growth_lessons.sample(r)


def run(*, steps=1800, seed=351774, name=NAME):
    if (ROOT / "adapters" / (name + ".pt")).exists():
        raise FileExistsError("use a fresh n1_sprout checkpoint name")
    train(
        steps=steps, seed=seed, base=BASE, name=name, rate=0.000155, stable_addresses=True,
        data=importlib.import_module("natlife.nominal_reader"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--seed", type=int, default=351774)
    torch.set_num_interop_threads(1)
    run(**vars(parser.parse_args()))

