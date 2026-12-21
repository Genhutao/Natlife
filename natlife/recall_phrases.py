"""Training material for the name / scene recall head. It is not loaded by serving."""

import json
import sys
from random import Random

import torch

from .concept_train import ROOT
from .continual import digest
from .dialogue_state import ROLES
from .theatre_train import train_voice

LINES = {
    "hello_peer": "你好，#。很高兴认识你。|好，#。以后我就这么叫你。|记住了，你叫#。|#，你好呀。这次我记下了。",
    "forget_peer": "好，我把刚才那个称呼放下。|我不再用之前的名字叫你了。|好，先不叫名字了。|我听到了，之前的称呼就不用了。",
    "forget_alias": "好，刚才给我的称呼就不用了。|那个外号先收起来吧。|好，我不再用这个别名了。|明白，你可以换个方式叫我。",
    "unknown_peer": "我这里还没有记准你的名字。怎么称呼你？|我还不确定该怎么叫你。|我没记清你的名字，能再告诉我吗？|我现在想不起你想用的称呼了，愿意再说一次吗？",
    "unknown": "我想了一下，这件事我没记清。|我还没想起来，能给我个提示吗？|手头的线索还不够，我不想乱猜。|我不太确定。你能多给一点线索吗？",
    "ask_my_name": "你叫#。|我记得你叫#。|你让我喊你#。|是#，我记着呢。",
    "ask_your_name": "我叫#。|你可以叫我#。|我现在叫#。|是#，这是我的名字。",
    "ask_give": "你让我递给你#。|是#。|我记得要给你的是#。|刚才你要的是#。",
    "ask_hold": "你让我保管的是#。|我记得是#。|你把#交给我保管。|是#，你让我先收好。",
    "ask_gift": "是#，谢谢你。|我收到的是#。|你送了我#。|你送的礼物是#。",
    "ask_lost": "你说找不到#了。|你刚才在找#。|你说丢的是#。|是#，一起想想上次在哪儿见过吧。",
    "ask_destination": "我们准备去#。|刚才说的是#。|我记得咱们要去#。|目的地是#。",
    "ask_rendezvous": "约好在#见。|我们在#碰头。|你说在#会合。|我记得地点是#。",
    "ask_food": "刚才聊到的是#。|我记得是#。|你刚刚说了#。|我们聊到了#。",
    "ask_wait": "我们在等#。|等的人是#。|刚才说等#一起走。|你让我等等#。",
    "ask_call": "你让我去喊#。|刚才你想叫#。|我记得是#。|你想见的人是#。",
    "ask_relay": "#托你跟我问好。|是#。|你替#向我问了好。|那声问好是#托你带来的。",
    "ask_story": "你让我讲一个关于#的故事。|刚才提到的主角是#。|这个故事跟#有关。|我记得是#。",
}
PERSONAL = {
    ("cat", "ask_my_name"): "#，我记得你的声音，喵。|你叫#，对吧，喵？|喵，是#。|你是#，我听见啦。",
    ("cat", "ask_your_name"): "喵，我叫#。|这只小猫叫#。|叫我#就好，喵。|#，喵！喊我一声就跑过来。",
    ("knight", "ask_my_name"): "同行的人叫#。|你叫#，我记在旅簿里了。|当然记得，#。|你的名字是#，旅伴。",
    ("knight", "ask_your_name"): "在下#。|骑士#，向你致意。|我的名字是#。|叫我#便是。",
    (
        "villain",
        "ask_my_name",
    ): "#，我记得每个对手。|你叫#，这可难不倒我。|#，别小看我的记性。|当然是#，怎么会忘了你。",
    ("villain", "ask_your_name"): "我叫#，记住了。|#，够响亮吧？|你面前的反派叫#。|我可是#。",
    ("cat", "ask_hold"): "你交给我的是#，喵。|喵，#。我用爪子护着呢。|你让我守着#，喵。|是#，我可没忘。",
    ("knight", "ask_hold"): "你把#托付给我了。|是#，旅伴。|你要我守好#。|我保管着#。",
    ("villain", "ask_hold"): "托我保管的是#。|是#，我还记得约定。|我答应替你收好#。|#。反派也讲信用。",
}
SCENES = tuple(LINES)


def variants_for(role, scene):
    a, b, c, d = PERSONAL.get((role, scene), LINES[scene]).split("|")
    return a, b, c, d


if __name__ == "__main__":
    seed = 73917
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    report, ckpt = train_voice(3700, Random(seed), sys.modules[__name__], ROLES, 144)
    path = ROOT / "adapters/n1_recall_voice.pt"
    torch.save(ckpt, path)
    report.update(seed=seed, sha256=digest(path))
    (ROOT / "results/train_n1_recall_voice.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
