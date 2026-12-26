"""Learn short nominal references from aligned mentions of other objects."""

import torch
from torch import nn


class NameLink(nn.Module):
    def __init__(self, endings):
        super().__init__()
        self.endings = endings
        self.scorer = nn.Linear(6 + len(endings), 1)

    def features(self, full, short):
        overlap = max(
            (n for n in range(1, min(len(full), len(short)) + 1) if full.endswith(short[:n])), default=0
        )
        tail = short[overlap:]
        return [
            float(full.endswith(short)),
            float(short in full),
            float(overlap > 0),
            float(overlap >= 2),
            float(len(full) > len(short)),
            float(len(tail) > 1),
            *(float(overlap > 0 and tail == ending) for ending in self.endings),
        ]

    @torch.inference_mode()
    def match(self, names, mention):
        if not names:
            return []
        features = torch.tensor([self.features(name, mention) for name in names])
        return [
            name
            for name, p in zip(names, self.scorer(features).sigmoid().flatten().tolist())
            if p >= 0.90
        ]


def train_names():
    # Separate vocabulary from evaluation. Include false links that share a
    # modifier, a classifier or a head but denote distinct qualified objects.
    aliases = (
        "皮靴/靴子 铁锤/锤子 木桶/桶 白袜/袜子 邮袋/袋子 银盘/盘子 竹篮/篮子 玻璃瓶/瓶子"
        " 红枣/枣儿 铁棍/棍子 长绳/绳子 木梳/梳子 丝带/带子 草帽/帽子 黑皮鞋/鞋子 长袖套/袖套"
        " 蓝雨伞/伞 红丝巾/丝巾 铅笔/笔 大背包/背包 旧画册/画册 皮袍/袍子 破旧的门锁/门锁"
        " 热水壶/水壶 黄色皮带/皮带 木板凳/板凳 花布包/包 蓝色桌布/桌布 作业本/本子"
    ).split()
    distractors = (
        "木框/木头 梨树/梨子 花盆/花瓶 铜锣/铜碗 画板/板凳 黑木箱/木盒 旧手袋/新手袋"
        " 旧雨鞋/新雨鞋 花盆/盆花 白鞋/黑鞋 树叶/叶片 盆栽/栽培 手表/表面 黑铁棍/棍棒"
        " 木床/床垫 大衣柜/柜门 粉笔/笔帽 木制台灯/灯油 钥匙环/钥匙 老李/小李 竹管/管道"
        " 红玻璃瓶/玻璃罐 纸袋/包装袋 绿皮球/皮箱 钟表/表带 铁锤/锤头 茶壶/壶盖 红书包/包裹"
    ).split()
    positive = [pair.split("/") for pair in aliases]
    negative = [pair.split("/") for pair in distractors]
    endings = tuple(
        sorted({short[-1] for full, short in positive if full.endswith(short[:-1]) and len(short) > 1})
    )
    net = NameLink(endings)
    rows = (
        positive
        + negative
        + [[a[0], b[1]] for a, b in zip(positive, positive[1:]) if a[0][-1] != b[0][-1]]
    )
    x = torch.tensor([net.features(a, b) for a, b in rows])
    y = torch.arange(len(rows)).lt(len(positive)).float()
    opt = torch.optim.Adam(net.parameters(), lr=0.08)
    for _ in range(600):
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(net.scorer(x).flatten(), y)
        loss.backward()
        opt.step()
    return net.eval()
