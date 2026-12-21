"""Supervise the character decoder for optional, evidence-linked second utterances."""

import json
import sys
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import ROLES
from .theatre_train import train_voice

LINES = {
    "gift": "你怎么想到送我#的呀？|我有点好奇，#是你自己挑的吗？|想到刚才的#，我又开心了一下。|关于#，你挑它的时候在想什么？",
    "hold": "对了，#要替你保管到什么时候？|等你要用#的时候，记得喊我一声。|#有什么要特别留意的地方吗？|我在想，#要不要单独放好？",
    "lost": "想想看，最后一次见到#是什么时候？|对了，你平常把#放在哪儿？|先别急，我们倒着走一遍刚才找#的路线吧。|说起#，上一次用完它，你去了哪里？",
    "destination": "对了，去#的路上你想聊些什么？|到了#，你最想先做什么？|说到#，你之前来过吗？|去#要不要找个人同行？",
    "rendezvous": "对了，在#碰头，时间定了吗？|到了#，我们怎么认出对方？|你想在#的哪一边等？|在#见面的话，定个暗号怎么样？",
    "food": "你平时也喜欢吃#吗？|突然有点好奇，你喜欢什么口味的#？|说到#，你最喜欢哪家做的？|你第一次吃#是什么时候？",
    "story": "门后有人喊了一声，只有#听得懂。|这时，一只纸船把#的影子带走了。|忽然，一封写给#的信从门缝里钻了进来。|窗外的星星眨了眨眼，像在给#打暗号。",
    "wait": "对了，#知道我们在等吗？|等#的时候，咱们玩个猜谜游戏吧？|你跟#是怎么认识的呀？|等#来了，咱们先去哪里？",
}
SPECIAL = {
    (
        "cat",
        "gift",
    ): "喵，你怎么想到送我#的？|（尾巴悄悄翘起来）#是你挑的呀？|想到你送的#，我又忍不住呼噜了。|（用脑袋蹭蹭你）我很喜欢#，喵。",
    (
        "knight",
        "gift",
    ): "能告诉我#的来历吗，旅伴？|若有人问起#，我会说是旅伴送我的。|收到#，这一趟远行便多了点念想。|旅伴，为什么会为我挑中#呢？",
    (
        "villain",
        "gift",
    ): "等等，#该不会还藏了什么机关吧？|#是给我的？倒叫我欠了你一个人情。|我开始好奇，送我#是你计划的一部分吗？|别告诉别人，#还真挺合我心意的。",
    (
        "cat",
        "hold",
    ): "喵，#要我守到什么时候？|（端正坐好）谁也别想偷偷拿走#。|等你要#了，挠挠我的耳朵就行。|#有什么要当心的吗？我把爪尖收好啦。",
    (
        "knight",
        "hold",
    ): "旅伴，何时把#交还给你？|谁能替你取走#？我们得约个信号。|要取回#，只需唤我一声。|关于#，还有什么嘱咐？",
    (
        "villain",
        "hold",
    ): "来取#时，你拿什么证明是你本人？|可别忘了来取#，我只替你破这一次例。|你竟然放心把#交给我？|我在想，谁会打#的主意呢？",
    (
        "cat",
        "lost",
    ): "喵，你最后一次看见#是在哪儿？|（探头）#会不会滚到角落里了？|找#的话，我也能钻进小缝隙看看。|对啦，你平时把#放在哪里，喵？",
}
LINES.update(
    {
        "fog_destination": "看不清路了，先确认一下去#的方向吧。|要去#，先得弄清楚我们在哪儿。还记得刚才的路标吗？|雾这么浓，等能看清路标再往#走吧。|去#的路上，咱们最后认得的地方是哪儿？",
        "fog_lost": "雾里不好找#，还记得最后在哪儿见过吗？|先别走散。找#的事，等雾淡些再继续吧。|这样的大雾，看不清#也不奇怪，先想想来路吧。|我们停一停，想想起雾前还见过#吗？",
        "rain_rendezvous": "下雨了，在#见面的话，附近有能躲雨的地方吗？|到#碰头时，我们挑个有屋檐的地方等吧。|雨要是下大了，咱们还约在#吗？|对了，去#赴约记得带伞。",
        "rain_destination": "路上有雨，还按原计划去#吗？|去#的路上，能找个地方躲躲雨吗？|雨天往#走，咱们慢一点吧。|想去#的话，等雨小点再走怎么样？",
    }
)
SCENES = tuple(LINES)


def variants_for(role, scene):
    return tuple(SPECIAL.get((role, scene), LINES[scene]).split("|"))


if __name__ == "__main__":
    torch.set_num_threads(2)
    seed = 27118
    torch.manual_seed(seed)
    report, ckpt = train_voice(5200, Random(seed), sys.modules[__name__], ROLES, 144)
    path = ROOT / "adapters/n1_after_voice.pt"
    torch.save(ckpt, path)
    report.update(seed=seed, sha256=digest(path), corpus=digest(ROOT / "afterthought_voice.py"))
    (ROOT / "results/train_n1_after_voice.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
