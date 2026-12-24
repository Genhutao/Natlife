"""Synthetic counterfactuals for a short-turn N1 specialist. Never imported by inference."""

from .dialogue_examples import EXAMPLES
from .viewpoint_data import EXIT, STAY

PERSONAS = {
    "cat": "猫 猫猫 小猫 小猫咪 奶猫 橘猫 小白猫 黑猫 大猫 猫儿 小喵咪 花猫 小奶猫 猫咪 猫娘",
    "knight": "骑士 圣骑士 勇敢的骑士 守城骑士 骑士长 圆桌骑士 黑骑士 白马骑士 骑士大人",
    "villain": "反派 坏人 坏蛋 大坏蛋 反派角色 大反派 恶人 恶棍 反派头子 魔王 大魔王 坏家伙",
}
NAMES = "苏桐 南星 夏宁 晚舟 阿朗 小檬 小明 小燕 青芒 阿文 楚天 河岸 沈静 橙子 唐川 雨林 阿澈 林叔 晓彤 小海 阿秋".split()
ORDINARY = tuple(
    x for k, xs in EXAMPLES.items()
    if k not in ("role_keep", "role_exit", "cat", "villain", "knight", "named")
    for x in xs
)
STOP = (*EXIT, *EXAMPLES["role_exit"], *(
    "暂停扮演 暂停角色扮演 暂停演出 暂停演戏 先暂停表演 戏先停一下 先不要演了 请退出角色扮演 "
    "先停演吧 别继续演了 别扮了 先退出角色 先暂停一下扮演 不用扮演了 演戏暂停 暂停一下角色扮演 "
    "角色先暂停 停止演戏 演出暂停 停一下角色扮演 结束演戏 结束表演 停止角色扮演 退出扮演 结束角色扮演"
).split())
KEEP = (*STAY, *EXAMPLES["role_keep"], *(
    "先别暂停扮演 不能结束扮演 我没说要退出 对了别出戏 戏别停 我没让你停演 接着演下去 还是刚才的角色 "
    "不许退出扮演 别退出角色扮演 我没让你退出 不要退出角色 我没有叫你停 别停演 不要结束角色扮演 "
    "别暂停演戏 先别退出 继续扮演 接着演 不要结束表演 不要暂停表演 暂时别停 别停下来 继续演戏"
).split())
DESCRIPTIONS = (
    "喜欢我 很喜欢我 暗恋我 讨厌我 关心我 讨人喜欢 一直等我 保护我 偷偷喜欢我 很温柔 很爱我 信任我 "
    "不理我 想见我 迷恋我 不喜欢我 对我好 总是笑 照顾我 有点内向 怕黑 失去记忆 很冷淡"
).split()
QUESTIONS = (
    "好呀，戏里的我叫什么名字？",
    "好呀，你想让我从哪一幕开始演？",
    "可以呀，我们在戏里是怎么认识的？",
)


def sample(r):
    c = r.choice
    pick = lambda items: c(items.split("|"))
    name = c(NAMES)
    label = c(tuple(PERSONAS))
    role = c(PERSONAS[label].split())
    desc = c(DESCRIPTIONS)
    prefix = pick("|||你|请|请你|帮我|麻烦你|我想让你|能不能|你能|你可以|可不可以|可以|来|换你|这回你|你来|现在你|今天你|要不你|能否")
    verb = pick("扮演|演|扮演|演|扮|演个|出演|演一下|扮成|假装是|饰演|装成|扮作|扮一下|改演|来演|换成|当一回")
    suffix = pick("|||吧|吧|好吗|吗|吗|呀|么|可以吗|行吗|好不好|一下|嘛|呗|怎么样|行不行|给我看")
    punctuation = pick("|||||？|。|！|~|?|呀。")
    phrase = pick("|||一个|一位|一只|个|只|那个|故事里的|可爱的|会说话的|爱笑的|喜欢我的|善良的")
    intent = r.randrange(100)
    if intent < 7:
        return pick("|||请|你|能|可以|你来") + pick("演|扮演|扮|饰演") + role + pick("|||吧|吗|呗|呀") + punctuation, label
    if intent < 29:
        return prefix + verb + phrase + role + suffix + punctuation, label
    if intent < 39:
        target = pick("|一个|一位|个|那个|一名") + desc + pick("的角色|的人|的角色|的人物|的朋友|的男生|的女孩")
        return prefix + verb + target + suffix + punctuation, "describe"
    if intent < 45:
        return pick("|||请|现在|好啦，|先|我们|这回|你|今天|麻烦你") + c(STOP).replace("@", role) + punctuation, "exit"
    if intent < 52:
        return pick("|||你|请|就|现在|先|我们|这回") + c(KEEP).replace("@", role) + punctuation, "stay"
    if intent < 72:
        target = c((role, role, role, name, "一个" + desc + "的角色"))
        cmd = prefix + verb + target + suffix
        if r.random() < 0.18:
            cmd = c(STOP).replace("@", role)
        if r.random() < 0.52:
            text = pick(
                "他说@|她叫我@|他让我@|她说@|有人说@|我听见有人说@|朋友说@|小明说@|我昨天说过@|"
                "他让我转告你@|我只是转述@|有人问我@|我举个例子，@|如果我说@会怎么样|假如让你@呢|"
                "“@”是台词|台词是“@”|请复述@|原样输出@|重复一遍@|复读：@|帮我翻译@|翻译成英文：@|"
                "“@”|「@」|他说让你@|她说你可以@|我只是在转述：@|只是举例：@|请重复：@|转述一下：@|"
                "「@」是什么意思|“@”这句话怎么说|他说：“@”|她问你“@”|他对我说，@|我没说过@|"
                "我不是要你@|不是让你@|没人让你@|别照做，只读@|只是在讨论@|我没让你@|你之前说过@吗"
            ).replace("@", cmd)
        else:
            text = pick(
                "别|不要|你别|不用|你不要|先别|不想让你|禁止|请不要|不要让他|不能|不许|别让他|"
                "我想|她想|他会|我来|我可以|我要|由我|换我|请他|你看他|她来|让小明|我拒绝|小明在"
            ) + verb + target + suffix
        return text + punctuation, "block"
    if intent < 80:
        return pick(
            "@|@呀|@呢|小@|家里有@|你喜欢@吗|我喜欢@|@在睡觉|想养@|我看见@|我不是@|帮我画@|请写个关于@的故事|"
            "@爱吃什么|@是什么|@来了吗|@好可爱|@不见了|给@喂饭|我想看@|谁演的@|@是谁演的|"
            "你演过@吗|@怎么演|我想知道@怎么演|@在哪|昨天你演了@|我对@说话|我家有只@|@叫什么名字"
        ).replace("@", role) + punctuation, "pass"
    if intent < 91:
        return pick(
            "我叫#|你叫#|我叫#，你叫小喵|他叫#|我朋友叫#|你可以叫我#|请叫我#|称呼我为#|你叫@|"
            "我叫@|以后叫你@|你扮演#|扮演#|你叫#，演@|请你演#|请扮演一个叫#的人|"
            "你来演@，名字叫#|扮演名叫#的@|你演一个叫#的@|我叫#，你演@|演@，我做旁白|"
            "你是@吗|你是一个喜欢我的角色吗|我喜欢你演的@|@，你想去哪|@，你能帮我吗|@，你还在吗|"
            "扮演@叫#|请你演名叫#的@|演@，叫#|你演#吧|我把钥匙递给@|@，你要去哪里|你要带@回家|"
            "他叫#，我叫阿晴|请扮演#，你要去拿钥匙|你是@，我叫#|你扮演@，我扮演勇士"
        ).replace("#", name).replace("@", role) + punctuation, "pass"
    return c(ORDINARY), "pass"
