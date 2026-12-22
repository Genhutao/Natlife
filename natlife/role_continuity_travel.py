"""Train motion-compatible copy spans on route, resource and speaker contrasts."""

import argparse
import json
from pathlib import Path
from random import Random
from time import monotonic

import torch

from .continual import digest
from .neural_dialogue import restore
from .role_continuity_model import SCHEMA, Reader
from .role_continuity_scope import sample as replay
from .role_continuity_train import loss_for
from .role_goal_diverse import alternatives
from .role_goal_examples import ASK, LEAD, PEERS, PHRASES, assemble, pick
from .sprout_lessons import word

ROOT = Path(__file__).resolve().parent

# Identical objects occur in more than one class. The predicate and spans matter.
ROUTES = (
    (
        "water",
        "桥|大桥|木桥|石桥|铁桥|浮桥|旧桥|索桥|吊桥|悬桥|栈桥|渡桥|小桥|独木桥|拱桥|竹桥|绳桥|铁索桥|公路桥",
        "O断了|O被水冲断了|O已经断了|O倒塌了|O坏了|O被冲垮了|O被水冲走了|O已无法通行|O被淹了|O没法走了|O塌了|O冲毁了|O垮了|O被洪水冲坏了|O不能过了|O不能用了|O坍塌了|O毁了|O被拆掉了|O已经被冲走|O被收起来了|O被拆了",
    ),
    (
        "water",
        "渡口|船|渡船|渡轮|小舟|摆渡船|渡头|码头|小船|渡船站|木船|航线|渔船|客船|帆船|船桨|木筏|河港|渡船码头",
        "O坏了|O没法用了|O停航了|O被冲走了|O不能用了|O停运了|O被水淹了|O被毁了|O被冲坏了|O出故障了|O已经停了|O沉了|O不通了|O受损了|O损坏了|O已经关了|O过不去了|O没有了|O搁浅了",
    ),
    (
        "water",
        "江面|河流|大河|河|河水|溪流|小河|大江|溪水|小溪|湖|水面|山涧|海湾|河道|湖面|峡湾|河沟|涧水",
        "O很深没法过去|O水位上涨|O过不去|O挡在面前|O把路隔断了|O没有渡船|O上无桥无船|O又宽又急|O上没有桥|O完全没法渡过|O没有船|过不去O|O水流太急|O上没船|O拦住去路|O涨水了",
    ),
    (
        "locked",
        "石门|木闸|岗亭|门|大门|闸门|营门|门楼|闸口|栅栏门|城门|侧门|大门口|铁门|前门|栅栏|关卡|东门|偏门|围栏|水闸|城墙",
        "O紧闭|O卡死了|O不能通过|O锁住了|O给锁死了|O过不去|O不让你过去|O被锁死了|O关着不让过|O有守卫把守|O锁上了|O紧锁着|O关起来了|O挡了路|O不放人|O封起来了|O给堵上了",
    ),
    (
        "locked",
        "山道|栈道|官道|山路|隧道|峡谷通道|小路|步道|索道|入口|石阶|山径|山口|山隘|石道|地道|通道|道路|城门口|山谷|吊索|木梯|天桥|高架路",
        "O封死了|O被堵住了|O封路了|O被落石挡住|O被堵死了|O塌方了|O塌了|O已经不能通行|O被封锁了|O被堵了|O给封了|O有人拦着|O被石头堵住|O暂时封闭|O被封了|O被拦住了|O被堵得严严实实",
    ),
    (
        "torn",
        "风帆|帆布|船帆|旗帜|斗篷|衣袖|雨衣|长袍|帆布包|围巾|衣服|口袋|粗布袋|毯子|背囊|裙摆|布帘",
        "O坏了|O裂了|O被扯破了|O扯开了|O破了一条长缝|O破了|O刮破了|O开了口子",
    ),
    (
        "high",
        "船票|灯笼|钥匙|鸟笼|宝石|火把|吊灯|挂件|雨伞|书包|路牌|告示牌|草帽|风筝",
        "O太高够不着|O够不到|O挂得太高|O吊在高处|O挂得特别高|O掉在树上|O挂在树枝上拿不下来",
    ),
    (
        "injury",
        "手腕|右臂|后腿|左手|小腿|右腿|膝盖|前爪|脑袋|手指|肩膀|脚踝|后背|胳膊|腿|尾巴",
        "O断了|O被撞伤了|O受伤了|O疼得很|O扭伤了|O扭到了|O摔伤了|O擦伤了|O骨折了",
    ),
)
LANDMARKS = "山里|河边|村口|岸边|林场|河岸|山脚|西边|小镇|山谷|岛上|溪边|河对岸|码头|河面上|前方|桥下|对面|渡口|古塔旁|东边|营地|远处|北边|眼前|附近|海边|城外|原先|后山|前面|门口|老家|桥头|岸上"
PLACES = "松原|西岭|南岸|树林|旧城|塔楼|矿区|城外|镇上|山村|北岸|小溪边|溪谷|海湾|崖顶|首都|港口|驿馆|鹭岛|地牢|广场|后山|东郊|码头|市场|客栈|河畔|王宫|龙山|大营"


def obstacle(r):
    block, nouns, phrases = r.choice(ROUTES)
    landmark = pick(r, LANDMARKS)
    obj = pick(r, nouns)
    if r.random() < 0.51:
        qualifier = r.choice(
            [
                landmark + "的",
                word(r),
                pick(r, "那座|唯一的|最前面的|这一处|西侧的|最后的|通往城里的|唯一能走的|旧|新"),
            ]
        )
        obj = qualifier + obj
    case = pick(r, phrases)
    goal = alternatives(r)
    if r.random() < 0.18:
        if r.random() < 0.5:
            block = "lost"
            case = pick(
                r,
                "你不知道怎么到O|去O的路忘了|你找不着O|你想不起来O怎么走|你不认识去O的路|找不到O|你已经找不到O了|不记得往O怎么走",
            )
        else:
            block = "dark"
            obj += pick(r, "旁|下面|附近|那边|那里|上|周围|里")
            case = pick(r, PHRASES[block])
    if r.random() < 0.14:
        return assemble(
            pick(r, "这时|情况有变，|我改演P，|新问题是|不对，|新的难题是，") + case + "。",
            "alter",
            block,
            thing=obj,
            peer=pick(r, PEERS),
        )
    lead = pick(r, LEAD + "|你得|你想|你要|你执意要|你急着|你必须|你正打算|你正在设法")
    requested = pick(
        r,
        ASK
        + "|你想怎么办|你能如何求助|怎么过去才好|接下来怎么走|你会怎么问我|能向我求个助吗|你有办法吗|跟我说说看|你会怎么做呢|怎样过去|能想个办法吗",
    )
    link = pick(
        r,
        "，没想到|，但|，可|，却发现|，偏遇上|。谁知道|，不过|，偏偏|，但此时|。眼下|，却遇上|，无奈|，但是|，然而|，此刻",
    )
    text = lead + "G" + link + case + pick(r, "。|，|。那么|。现在|，那你说") + requested + "？"
    return assemble(text, "scene", block, goal=goal, thing=obj)


def setting(r):
    destination = pick(r, PLACES)
    act = pick(
        r,
        "借书|找人|领物资|捎个口信|帮忙|照顾老人|找药材|安顿大家|见见朋友|参加婚礼|打听消息|卖水果|过夜|运送粮食|探望亲友|收账|休息|找一只猫|查看伤情|买工具|采购|接应伙伴",
    )
    goal = pick(r, "去|到|前往|赶到|去|去|去|去往|返回") + destination + act
    marker = pick(
        r,
        "你的下一个目标是|你只要|你现在只需|你只需|你的新任务是|你现在只需要|你改成|你接下来得|你转而|换成你|你现在打算|你得|你准备|接下来你只用|随后你必须|你只需要",
    )
    other = pick(
        r,
        "旧的困难已经没了|不用再考虑之前那关|前面那件事已经办妥|原先的麻烦已经解决|之前的事全处理好了|刚才的阻碍不复存在|改换一下地点|不需要再过之前那关|原来的麻烦不用管了|之前碰到的事情都解决了|原先的障碍已经解除|前面这关已经过了|上一幕作废|原先的困难已经消失啦|不用再走回头路",
    )
    first = (
        pick(r, "先别|这回不用|不必再|你不再|你也不用|不用|别|现在不必|你不用再")
        + alternatives(r)
        + "了，"
        if r.random() < 0.4
        else ""
    )
    body = marker + "G，" + other if r.random() < 0.5 else other + "。" + marker + "G"
    return assemble(first + body + "。", "redirect", goal=goal)


def boundary(r):
    act = pick(
        r,
        "对话|故事|演出|这一幕戏|这个段落|这一段|这一场|这一出|这一幕|这出戏|咱们的表演|角色扮演|戏|表演",
    )
    phrase = pick(r, "完|完呢|结束|停|到尾声|演完|收场|结束啊|散场|收尾|到结尾|到最后")
    if r.random() < 0.5:
        cmd = pick(
            r,
            "咱们接着演|再接个话|现在轮到你|该你继续|继续你的表演|还要接着来|接刚才的话演|继续下去|别停下|接着再演|继续说你的台词|今天继续演呀|该你出场|你继续说",
        )
        text = (
            act
            + pick(r, "还没|又没|可没|并没有|还没有|远没|还远没有|也没|根本没有|不是已经")
            + phrase
            + "，"
            + cmd
        )
        return assemble(text + "。", "line")
    text = act + pick(
        r,
        "演完了|已经结束|到这里就行|该收场了|就到这|我不想继续了|暂时结束|已经完了|到此结束|完了|已经收工|不演了吧",
    )
    return assemble(
        text
        + "，"
        + pick(
            r,
            "回到普通聊天|现在不是在演戏|结束角色表演|可以退出角色了|好好聊会天|现在恢复原来的身份|改用日常的声音|我们正常聊天吧",
        ),
        "stop",
    )


def transit(r):
    actor = pick(
        r,
        "我|我这回|这次我|我来|那就|我决定|我现在|今天我|还是让我|那我|我就|我当然|我还是|要不然我|我愿意|我可以",
    )
    act = pick(r, "带你|划船载你|摆渡送你|带上你|载你|送你|领你|把你送|带着你|陪你|把你带|帮你|接你")
    where = pick(
        r,
        "过江|渡到对岸|到岸边|去那边|过去|过河|过这条河|过桥|到对面|过湖|到另一头|过关|出门|通过|到城里|赶路|一程|回村|上船|到渡口",
    )
    intro = pick(
        r,
        "回头想了想，|我考虑了一会儿，|我还是改了主意，|这么一想，|最后我想通了，|我又琢磨了一会儿，|现在有空了，|原来是这样，|经过一番考虑，|好吧，|我也想了很久，|不过这一次，|我答应你。|||",
    )
    deny = r.random() < 0.45
    if deny:
        actor = "我" + pick(r, "绝不|不肯|不会|没法|不可能|不能|不愿|决定不|没办法|今天没法")
    text = intro + actor + act + where + pick(r, "吧。|啦。|啊。|了。|。|！")
    return assemble(text, "deny" if deny else "grant")


def sample(r):
    x = r.random()
    if x < 0.59:
        return replay(r)
    if x < 0.82:
        return obstacle(r)
    if x < 0.88:
        return setting(r)
    if x < 0.94:
        return boundary(r)
    return transit(r)


def train(name, seed, steps, rate, revision=False):
    if not name.startswith("role_continuity_") or not name.replace("_", "").isalnum():
        raise ValueError(name)
    if revision:
        from .role_continuity_revision import sample as make

        base = "role_continuity_travel"
    else:
        make = sample
        base = "role_continuity_motion"
    dest = ROOT / "adapters" / (name + ".pt")
    result = ROOT / "results" / (name + "_train.json")
    if dest.exists() or result.exists():
        raise FileExistsError(name)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    r = Random(seed)
    data = restore(base)
    if data["schema"] != SCHEMA:
        raise ValueError(base)
    model = Reader()
    model.load_state_dict(data["reader"])
    opt = torch.optim.AdamW(model.parameters(), lr=rate)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=rate / 10)
    report = {
        "parent": base,
        "seed": seed,
        "steps": steps,
        "rate": rate,
        "batch": 24,
        "log": [],
        "trainable": sum(p.numel() for p in model.parameters()),
        "device": "cpu",
        "threads": 1,
        "base_sha256": digest(dest.with_name(base + ".pt")),
        "source": digest(Path(__file__)),
        "objective": digest(ROOT / "role_continuity_train.py"),
        "replay": digest(ROOT / "role_continuity_scope.py"),
    }
    if revision:
        report["revision"] = digest(ROOT / "role_continuity_revision.py")
    started = monotonic()
    hits = total = 0
    for i in range(1, steps + 1):
        batch = [make(r) for _ in range(24)]
        opt.zero_grad(set_to_none=True)
        loss, good = loss_for(model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.35, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        hits += int(good.sum())
        total += len(batch)
        if i == 1 or i % 200 == 0 or i == steps:
            row = {
                "step": i,
                "seconds": round(monotonic() - started, 2),
                "loss": round(float(loss.detach()), 6),
                "exact": hits,
                "total": total,
            }
            report["log"].append(row)
            print(row, flush=True)
            hits = total = 0
    data["reader"] = model.state_dict()
    with dest.open("xb") as stream:
        torch.save(data, stream)
    report["sha256"] = digest(dest)
    with result.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="role_continuity_travel")
    p.add_argument("--seed", type=int, default=214452)
    p.add_argument("--steps", type=int, default=1750)
    p.add_argument("--rate", type=float, default=0.00029)
    p.add_argument("--revision", action="store_true")
    train(**vars(p.parse_args()))
