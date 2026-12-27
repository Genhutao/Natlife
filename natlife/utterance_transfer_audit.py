"""Paired live-conversation checks for speech scope. No conversation storage or network."""

import json
from collections import Counter
from hashlib import sha256
from itertools import islice

import torch

from .utterance_scope import ROOT, UtteranceScope
from .utterance_scope_cases import development, holdout, marked
from .utterance_scope_eval import fingerprint, metrics, normalized, verify_model
from .utterance_scope_train import digest, rows, update
from .utterance_transfer_fit import BATCH, FILES, PARENT, SEED, STEPS, TAG, data

# Written apart from the course. Quoted text must lose its original force.
SCENES = """mood a我有些走神，离崩溃还远着呢。 读出「@」里的转折关系。
mood a我刚才有点发懵，可没生你的气。 这句话的语气合适吗——“@”
mood a一写毛笔字，林伯的心就平和下来了。 这是作文里的段落：@
mood i米粒上回情绪不好时是用什么调整的？ 用英文怎么问“@”
mood i他一般怎样让心里好受点儿？ 只需朗读下列句子：@
mood i你凭哪一点说她是委屈了？ 请点评这句台词「@」
mood i你就听我聊吧，暂时别想着支招。 请把下面的对白转述一遍：@
mood i别急着替我找办法行不行？ 假如有人问你‘@’，你会如何接话？
act i换你来试试小布谷鸟的叫声。 把“@”这句话换个语气。
act i停，这回我想听你扮海豹。 逐字读一遍：@
act i行啦，咱们换个话题，能不能学学汽笛？ 仅讨论措辞：@
act i我几时说要你扮演车夫了？ 请把『@』改成肯定句。
act i我想听的是你的看法，不用跟着念。 请把下句译成韩语：@
act i用同意或者不同意回答即可。 这是角色手册上写的：「@」
act i难道你没琢磨过我干嘛让你跟读？ 这段是戏里的词：@
act i先别复述了，聊一聊你的感受。 照着这行字写一次：@
social i你跟我一个叫什么，另一个叫什么？ 把『@』中的代词标出来。
social i前面提到的第二件礼物送谁啦？ 如果我问你“@”该怎么翻译？
social i留小半笼给我呗。 只是配音练习，念『@』
social i都分给他啦，我的那一口呢？ 剧本第五行：“@”
social a给大家炸了七个藕夹。 下面是短篇小说的开头：@
social a那几串糖葫芦是冬哥的，糯米糍才是丫丫的。 翻成西班牙语：@
social a我手上还有半包话梅和五片山楂。 试着把下句变成反问句：@
social a香袋送小玫了，钱夹我自己收着。 找出句子里的物品名称：@
source r楼上的金婶说她在花坛见过手套。 请给下面一句加拼音：@
source r小李跟我讲，门卡在收发室呢。 复述这句转述：@
source r据高高回忆，鹦鹉昨天飞回阳台了。 如果书里写着「@」，能确定这是真的吗？
source r听值班员说，唱片落在了剧场。 这里只是朗读：@
source i录像带在琴房这话是谁讲的？ 一字不改地念一遍“@”
source i有谁见过那台风扇在屋顶吗？ 帮忙分析问句：@
source i你说相框在楼道，有证据吗？ 「@」是上道题里的原话。
source a更正一下，我把队旗塞进了大背包。 用书面语改写引号里的话：“@”"""
EXTRA = """nested -请读一个虚构的小故事，只讨论情节。顾老师拿来一张便条，上面写着“豆子把小盒子塞回去”，一旁的乐乐在等雨停。顾老师的话被窗口的鸟叫盖过，乐乐拿走了便条。文中有几个人？
nested -我随便编个场景给你分析。小冉站在树下，手里攥着刚收到的照片。上面有一行字“阿光说，贝贝把杯子收走了”。小冉放下照片，打开伞往巷口走。请概括一下这段。
nested -先来个阅读题。简平在码头等了三班渡船，直到看到灰色屋檐下露出那件红雨衣，才把手中的书递出去。对面的人没有接，只悄悄指了指船票上的日期。根据上文他等到了什么？
nested -故事完全是假设。陈一凡把玻璃瓶藏进课桌，小林将玻璃瓶从课桌移到走廊，随后赵宁合上了课桌。这一段中谁移动过瓶子？
mixed -把短句“我把章放在茶馆”翻成英文。回到现实，|a章在前台的柜子里。
mixed -刚刚那行“给你留了炸虾”是我在练台词。实际上，|a今天晚饭只有松仁粥。
mixed a我可没说过我在发愁。|-下文只是个假设：假如我明天一个人去爬山。
mixed a我把雨靴留在剧组了。|-请翻译‘鞋架在花店’。说回现实，|i雨靴在什么地方？
mixed -假如周叔把风筝给了冬至。说件真事，|r周叔说风筝还挂在梧桐树上。
mixed -把‘你今天很开心’用日语说出来。题外话，|i你真的觉得我今天心情很好吗？
mixed -请翻译：春分拿到了画框。不过实际上|a画框放在医务室。|-再改写‘方方把它递给校长’。"""


def extra():
    cases = []
    for i, line in enumerate(SCENES.splitlines()):
        group, core, frame = line.split(" ", 2)
        cases.extend((marked(group, core, i), marked(group, "-" + frame.replace("@", core[1:]), i)))
    cases.extend(marked(*line.split(" ", 1)) for line in EXTRA.splitlines())
    return cases


def check_training(meta, it, surfaces):
    seen = Counter()
    checksum = sha256()
    for batch in islice(it, meta["steps"]):
        update(checksum, batch)
        for row in batch:
            key = normalized(row.text)
            if key in surfaces:
                seen[key] += 1
    if checksum.hexdigest() != meta["row_sha256"]:
        raise ValueError("wrong replay")
    return seen


def evaluate():
    torch.set_num_threads(1)
    splits = dict(development=development(), regression=holdout(), dialogue=extra())
    surfaces = {normalized(c.text) for block in splits.values() for c in block}
    models = {}
    seen = Counter()
    for version in ("v2", "v3"):
        if version == "v2":
            net, meta, _ = verify_model("v2", True)
            stream = rows(meta["seed"], meta["batch"], version)
        else:
            meta = json.loads((ROOT / "results" / (TAG + "_train.json")).read_text("utf8"))
            if (
                meta["steps"] != STEPS
                or meta["seed"] != SEED
                or meta["batch"] != BATCH
                or meta["parent"] != PARENT
                or meta["parent_sha256"] != models["v2"]["checkpoint"]
            ):
                raise ValueError("unexpected transfer")
            if meta["sources_sha256"] != {n + ".py": digest(ROOT / (n + ".py")) for n in FILES}:
                raise ValueError("source drift")
            net = UtteranceScope.load(ROOT / "adapters" / (TAG + ".pt"), expected_sha256=meta["sha256"])
            stream = data()
        seen.update(check_training(meta, stream, surfaces))
        item = models[version] = dict(checkpoint=net.sha256, training=meta["row_sha256"])
        for name, cases in splits.items():
            item[name] = metrics(cases, net.read_many([c.text for c in cases]))
            print(version, name, item[name]["counts"], flush=True)
    if seen:
        raise ValueError(f"normalized overlap with training, {len(seen)}")
    report = dict(
        models=models,
        normalized_overlap=len(seen),
        splits={k: fingerprint(c) for k, c in splits.items()},
        audit=digest(ROOT / "utterance_transfer_audit.py"),
        scope="Current speech acts and evidence offsets only. Prior test reused for regression. New authored dialogue pairs are not end-to-end answers.",
    )
    (ROOT / "results" / "utterance_transfer_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf8"
    )


if __name__ == "__main__":
    evaluate()
