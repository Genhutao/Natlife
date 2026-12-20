"""Explicit role changes and compact session state. Never construct an answer here."""

import json
import re
from dataclasses import asdict, dataclass

KEEP_ROLE = re.compile(
    r"(?:没(?:有)?(?:让|叫|要|说|要求)|谁(?:让|叫)|别|不要|不许|不准|不用|不能|不想让|别再|请勿)(?:你|再|突然|随便|自己|擅自|就|现在|给我|又|[ ，,])*"
    r"(?:回来|回到|出戏|跳出|退场|结束|停止|退出|切回|恢复|变回)|继续(?:演|扮演)|保持(?:人设|角色)|别崩人设"
)
EXIT_ROLE = re.compile(
    r"(?<!别)(?<!不要)出戏|不演了|别演了|不用演了|不再扮演|不要扮演|停止扮演|结束扮演|退出扮演|结束角色|退出角色|"
    r"角色.{0,8}(结束|到此为止)|回到你自己|做回你自己|恢复默认身份|停止角色|不玩角色扮演了|退出扮演|解除角色|回到默认|不演啦|别扮演了|取消扮演|解除扮演|回到原来的你"
)
START = re.compile(
    r"(?<![我她他不])扮演|(?:你能|能不能|你可以|请你|你来|你去|你要|你会|能否|可以|帮我|换你|来|请|改|要|^)(?:扮演|演一下|演)|"
    r"(?:从现在(?:开始|起)|现在|接下来|今天|以后|此刻)[，, ]*你(?:现在)?(?:就是|是|叫|当)|"
    r"你现在(?:就是|是|叫|当)|你来当|请当|假装你是|假扮|(?:换个角色|角色扮演)[：:,， ]+(?:你是|你叫)|^你是一(?:只|位|名|个)"
)
SWITCH = re.compile(
    r"^(?:那|现在|接下来|你|再|请|我们|来|好[，,]?)*(?:换成|改成|改演|换演|换个角色[：:,， ]*|换你当|你叫)"
)
TYPES = re.compile(
    r"猫|骑士|侦探|护士|老师|中医|面试官|老朋友|船长|咖啡师|店主|店长|老板|魔法师|剑客|"
    r"狐狸|公主|精灵|同桌|学姐|学生|兔子|小狗|女仆|管家|诗人|医生|勇者|巫师|机器人|伙伴|朋友|"
    r"女友|男友|姐姐|妹妹|哥哥|弟弟|[一1][个位名只]|^我的|^我家|^一位"
)
PROFILE = re.compile(
    r"^(?:设定[是为：:]?|人设[是为：:]?|性格|她是|他是|你是(?:个|一)|她喜欢|他喜欢|你要用|说话要|请用.{1,8}的语气)"
)
PREFIX = "【本轮角色记录】"


@dataclass(frozen=True)
class Role:
    name: str
    detail: str
    cue: str

    def specialist(self, question):
        # "A [profession/animal] called N" leads with a performance request.
        # Use its regular scene voice, retaining the name for identity turns.
        if not self.name:
            return "social"
        if (
            re.search(r"叫.{1,12}的", self.cue)
            and TYPES.search(self.detail)
            and not re.search(r"名字|叫什|叫啥|是谁|称呼|叫什么|姓名", question)
        ):
            return "social"
        return "roles"

    def packet(self):
        return dict(role="system", content=PREFIX + json.dumps(asdict(self), ensure_ascii=False))

    def system(self):
        return f"角色扮演。你叫{self.name}。{self.detail}用第一人称和我对话，保持角色。"


def restore(message):
    if message["role"] != "system" or not message["content"].startswith(PREFIX):
        return None
    try:
        data = json.loads(message["content"][len(PREFIX) :])
        if not isinstance(data, dict) or not all(
            isinstance(data.get(k), str) for k in ("name", "detail", "cue")
        ):
            return None
        return Role(data["name"][:32], data["detail"][:150], data["cue"][:100])
    except ValueError:
        return None


def change(text, previous=None):
    """A new role supersedes preceding identities, even after a long dialogue."""
    text = text.strip()
    if previous and KEEP_ROLE.search(text) and not re.search("但(?:是)?现在|不过现在", text):
        return previous
    if EXIT_ROLE.search(text):
        return None
    if previous and PROFILE.search(text) and not re.search(r"[吗嘛？?]|扮演|角色扮演", text):
        detail = re.sub(r"^(?:设定|人设)[是为：: ]*", "", text)
        detail = re.sub(r"^[她他]是", "你是", detail)
        return Role(previous.name, (previous.detail + detail.rstrip("。") + "。")[-150:], previous.cue)
    if re.search(
        r"^(?:(?:我来|我想|由我|我会|我能|我可以|我在|他在|她在)(?:扮演|演)|谁|如何|怎么|什么是|你觉得|你知道|你还记得|你在|你正在|你刚才|你扮演的是谁)",
        text,
    ):
        return previous
    match = START.search(text) or (previous and SWITCH.search(text))
    if not match:
        return previous
    tail = text[match.end() :].strip()
    tail = re.sub(r"^(?:一下子|一下儿|一下下|一下|成|为|一回)?[：:\s]*", "", tail)
    if re.match(r"^(?:什|啥|谁|哪|我|自己|怎么|几|如何)", tail) and not tail.startswith(
        ("我的", "我家", "我多年")
    ):
        return previous
    parts = re.split(r"[，,。！!？?、：:；;\n]", tail, maxsplit=1)
    label = parts[0].strip()
    label = re.sub(
        r"(?:好不好|行不行|可不可以|可以吗|行吗|好吗|好嘛|好么|吗|嘛|么|吧|呀|呗|啦|呢|啊|哦|[~～])+$",
        "",
        label,
    ).strip(" “”‘’「」『』《》\"'")
    if (
        not label
        or label in {"谁", "什么", "什么角色", "哪个角色", "角色", "自己", "我", "我吗", "游戏"}
        or label.startswith(("的是", "过", "什么", "谁", "哪", "不", "怎么", "如何", "我来"))
    ):
        return previous
    detail = ""
    named = re.search(r"叫([\u3400-\u9fffA-Za-z·]{1,12})的(.+)", label)
    if named:
        label = named[1]
        detail = "你是" + named[2] + "。"
    elif (
        TYPES.search(label)
        or label.startswith(("我", "一", "个", "只", "名", "位", "叫"))
        or len(label) > 24
    ):
        return Role("", "", text[:100])
    if not re.fullmatch(r"[\w· .\-]{1,24}", label):
        return previous
    if len(parts) > 1:
        desc = re.split(r"[。！？!?\n]", parts[1].strip(), maxsplit=1)[0]
        if re.match(
            r"^(?:[她他你]是|[她他你]的性格|性格|设定|人设|一个|一位|一名|说话|温柔|高冷|开朗|害羞)",
            desc,
        ):
            detail += re.sub(r"^[她他]是", "你是", desc) + "。"
    return Role(label, detail[:150], text[:100])


def current(messages):
    """A web packet represents state immediately before the final user turn."""
    seed = next((r for m in messages if (r := restore(m))), None)
    users = [m["content"] for m in messages if m["role"] == "user"]
    if not users:
        return None, False
    role = seed
    if not seed:
        for q in users[:-1]:
            role = change(q, role)
    active = change(users[-1], role)
    return active, bool(active and (not role or active.cue != role.cue or active.name != role.name))
