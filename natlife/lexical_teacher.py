"""Offline lexical distillation targets from a user-supplied local GGUF.

No vocabulary vectors of the source model are included in project data.
Only similarities to groups of training words enter the student's lexicon.
For the extraction step alone, install gguf 0.19 with numpy support.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .concept_train import ROOT
from .continual import digest
from .timeline import symbols

TARGETS = ROOT / "adapters" / "lexical_affinity.pt"

# Coarse neighborhoods, including easily confusable functions. There are no
# indices here for correct answers or evaluation subjects.
GROUPS = (
    "高兴 开心 快乐 欢快 满意 幸福 喜悦",
    "悲伤 失落 难过 伤心 委屈 痛苦",
    "紧张 焦虑 害怕 恐惧 不安 担心",
    "生气 愤怒 不满 烦恼 烦躁",
    "平静 安心 放松 轻松 释然 安静",
    "感情 感觉 心里 感受 情绪 心情 心态",
    "状态 情况 怎么样 如何 怎么 怎样",
    "喜欢 喜好 偏爱 愿意 爱好 兴趣",
    "工作 休息 空闲 时间 闲 暇 业余",
    "费力 费劲 努力 累 体力 疲惫",
    "选择 挑 适合 哪个 建议 推荐",
    "准备 安排 考虑 想 计划 打算 决定",
    "事情 任务 项目 活动 内容 目标",
    "玩 跑步 运动 锻炼 健身 旅游 旅行",
    "绘画 书法 歌曲 音乐 读书 画画",
    "我 你 自己 我们 咱们 本人",
    "他 她 别人 谁 他们 其他",
    "姓名 名字 人物 角色 身份 称呼",
    "李 王 张 刘 陈 杨 林 赵 周 吴 孙",
    "小 大 阿 哥 姐 老 伯 叔",
    "老师 工人 律师 演员 医生 经理 学生",
    "同学 同事 家人 伙伴 朋友 亲戚",
    "表演 演 扮演 故事 小说 剧本 戏",
    "把 被 由 给 让 从 将",
    "得到 接收 收到 接过 收 取 接",
    "交给 送给 交 递 送 赠送",
    "保管 负责 帮忙 替 帮 代",
    "消息 听说 据说 说法 来源 传闻",
    "告诉 认为 表示 称 提到 说 讲",
    "查 确定 确认 核实 查看 检查",
    "实际 其实 原来 事实 最终 确实",
    "之后 然后 后来 随后 现在 已经",
    "以前 当时 曾经 之前 最初 先 刚",
    "上午 下午 今天 昨天 早上 晚上 中午",
    "周 星期 月 年 时间 日 时",
    "次 那 个 那个 一件 一点 那些",
    "上 下 里 内 里面 外 边 前 后",
    "左 右 顶 底 附近 旁边 地方",
    "位置 哪里 地点 何处 具体 方位",
    "寻找 找 找到 拿 取 看见 看到",
    "放 放在 摆 藏 保存 存放 收纳",
    "移动 移 转移 移到 搬 转 换",
    "箱 子 容器 包 盒 袋 书包",
    "卧室 客厅 房间 厨房 办公室 学校",
    "楼 馆 房 室 店 厅 院 屋",
    "桌子 家具 门 窗 柜 台 床 椅",
    "物品 东西 对象 工具 玩具 行李",
    "钢笔 书 电脑 手表 手机 耳机 钥匙",
    "食物 东西 饭 菜 午餐 晚餐",
    "吃 喝 点 只吃 吃了 吃饭",
    "面包 水果 面条 米饭 苹果 鸡蛋",
    "如果 假设 假如 要是 倘若 万一",
    "没 没有 不是 不 否认 不要",
    "但 然而 只是 却 可是 而 其实",
    "猜测 可能 或许 不确定 大概 也许",
    "举例 比如 例子 例如 示例 说明",
    "解释 翻译 改写 复述 重复 句子",
    "请问 什么 多少 哪 谁 怎么",
    "因为 所以 导致 理由 原因 为什么",
    "真 很 非常 最 太 特别 更 挺",
    "记得 记住 印象 回忆 忘记 还记得",
    "首先 然后 最后 现在 接着 原本",
    "换 更改 改变 更正 错误 纠正",
    "旁边 旁 附近 一块 一起 相同",
)


def read_terms(path):
    import gguf

    reader = gguf.GGUFReader(str(path))
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extra = [n for n in range(256) if n not in direct]
    table = {
        chr(c): b
        for b, c in zip(direct + extra, direct + list(range(256, 256 + len(extra))), strict=True)
    }
    tokens = reader.fields["tokenizer.ggml.tokens"]
    emb = next(t for t in reader.tensors if t.name == "token_embd.weight")
    words = {}
    for i, j in enumerate(tokens.data):
        try:
            s = bytes(table[ch] for ch in tokens.parts[j].tobytes().decode()).decode()
        except (KeyError, UnicodeDecodeError):
            continue
        if 1 <= len(s) <= 3 and all("\u4e00" <= c <= "\u9fff" for c in s):
            words[s] = i
    if len(words) < 1000:
        raise ValueError("expected a byte-level Chinese vocabulary")
    terms = list(words)
    chunks = []
    for k in range(0, len(terms), 128):
        block = emb.data[[words[t] for t in terms[k : k + 128]]]
        chunks.append(gguf.dequantize(block, emb.tensor_type))
    return terms, torch.from_numpy(np.concatenate(chunks))


def index(word):
    n = 0
    for x in symbols(word):
        n = n * 32768 + x
    return n


def affinity(terms, vectors, groups=GROUPS):
    codes = torch.tensor([index(w) for w in terms])
    vectors = F.normalize(vectors.float() - vectors.mean(dim=0), dim=-1)
    lookup = {w: i for i, w in enumerate(terms)}
    out = []
    for group in groups:
        hits = [lookup[w] for w in group.split() if w in lookup]
        if len(hits) < 2:
            raise ValueError("insufficient coverage for " + group)
        center = F.normalize(vectors[hits].mean(0), dim=-1)
        out.append(vectors @ center)
    score = torch.stack(out, 1)
    score = ((score - score.mean(0)) / score.std(0).clamp_min(1e-5)).clamp(-3, 5)
    score = score - score.mean(dim=1, keepdim=True)
    score = F.normalize(score, dim=1)
    order = codes.argsort()
    return codes[order], F.pad(score[order], (0, 0, 1, 0))


def run(model):
    torch.set_num_threads(1)
    if TARGETS.exists():
        raise FileExistsError(TARGETS)
    terms, matrix = read_terms(model)
    ids, features = affinity(terms, matrix)
    meta = dict(
        model=digest(model),
        implementation=digest(Path(__file__)),
        rows=len(ids),
        width=features.shape[1],
        source_width=matrix.shape[1],
        sizes=[sum(len(t) == n for t in terms) for n in (1, 2, 3)],
    )
    with TARGETS.open("xb") as f:
        torch.save(dict(keys=ids, targets=features, meta=meta), f)
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    run(**vars(parser.parse_args()))
