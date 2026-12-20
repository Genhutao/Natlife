"""Personal episodic memory for the local web runtime. No assistant text is a source."""

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from uuid import uuid4

import torch

from fusion.patch_memory import Patch, PatchMemory, PatchStore

from .dialogue_focus import CORRECTION, DENY, MOVEMENT, prior_preference, relocation
from .preferences import preference, requested, response, statements
from .recall_cues import SALIENCE, CueIndex, meal, triggers

DAY = re.compile(
    r"(?<!\d)\d{1,4}天前|大前天|前天|昨天|昨日|今天|今日|昨晚|今早|昨早|今晚|\d{4}[-/年]\d{1,2}[-/月]\d{1,2}日?"
)
REL = {"大前天": 3, "前天": 2, "昨天": 1, "昨日": 1, "昨晚": 1, "昨早": 1}
SENSITIVE = re.compile(
    r"密码|密钥|口令|验证码|身份证|银行卡|token\b|api.?key|sk-[\w-]+|password|secret", re.I
)
ASK = re.compile(
    "吗[？?。！]?$|[?？]|什么|啥|干嘛|怎么|谁|多少|哪[儿里个天]|记得|记不记得|帮我|能不能|能否|如何|请问|概括|总结|回忆|回顾|复盘"
)
REPORT = re.compile(
    r"^(?:更正[，,:：]?|其实|刚才|之前|最近|今天|今晚|今日|昨天|昨日|昨晚|今早|前天|大前天|上午|下午|早上|晚上|中午|我|后来|终于|刚刚|这几天)|^\d{4}[-/年]"
)
UNCERTAIN = re.compile(
    "假设|如果|比如|举例|假如|想象|可能|打算|准备去|计划去|明天|后天|将会|算了|开玩笑|假装|扮演|编一个|写一段|小说里"
)
CATEGORY = [
    ("阅读", r"图书馆|读书|还书|借书|看书|读了|书店"),
    ("出行", r"骑车|自行车|旅游|旅行|火车|飞机|地铁|爬山|出差"),
    ("运动", r"球场|健身|打球|跑步|打篮球|游泳|慢跑|羽毛球|运动"),
    ("创作", r"画画|绘画|画了|素描|插画|写作|写了|摄影|拍照|拍了|设计"),
    ("音乐", r"听歌|唱歌|音乐|钢琴|吉他|练琴"),
    ("学习", r"课程|作业|学校|复习|上课|考试|学习|练习|学了"),
    ("工作", r"项目|开会|同事|预算|汇报|程序|编程|代码|加班|工作|会议|调试|开发|报告"),
    ("生活", r"做饭|午饭|晚餐|整理|买了|做了|吃了|收拾|修了|打扫|逛街|去了|放在|见了"),
]


def topic(s):
    if re.search("我(?:的)?(?:名字|叫|住在|今年)|我(?:最|不|很)?喜欢|我的.{1,10}叫|我的偏好", s):
        return "个人信息"
    if meal(s):
        return meal(s)
    if SALIENCE.search(s):
        return "强印象"
    return next((k for k, p in CATEGORY if re.search(p, s)), "日常")


def day_for(s, today):
    m = DAY.search(s)
    if not m:
        return None
    ref = m[0]
    if ref.endswith("天前"):
        return today - timedelta(days=int(ref[:-2]))
    if ref[0].isdigit():
        try:
            return date(*map(int, re.findall(r"\d+", ref)))
        except ValueError:
            return None
    return today - timedelta(days=REL.get(ref, 0))


def grams(s):
    s = re.sub(
        r"[，。！、\s,.?？]|我|你|昨天|今天|以前|记得|之前|什么|一下|知道|大概|事情|请问|做了",
        "",
        s.lower(),
    )
    return {s[i : i + 2] for i in range(len(s) - 1)}


def features(texts):
    x = torch.zeros(len(texts), 768)
    for i, s in enumerate(texts):
        for g in grams(s):
            h = int.from_bytes(hashlib.blake2b(g.encode(), digest_size=4).digest(), "little")
            x[i, h % x.size(1)] += 1 if h & 1024 else -1
    return torch.nn.functional.normalize(x)


@dataclass
class Recall:
    text: str
    ids: list[str]
    kind: str


RECAP = re.compile(
    r"(?:刚才|前面|之前|上文|上面|刚刚|这段|本次|最近).{0,10}(?:聊|谈|说|讨论|讲|提到).{0,8}(?:什么|啥|哪些)|(?:概括|总结|回顾|梳理).{0,10}(?:对话|上文|聊天|刚才|前面)|上文.{0,6}(?:大意|内容|意思)"
)


def overview(question, focus):
    if not RECAP.search(question):
        return None
    groups = defaultdict(list)
    ids = []
    for i, raw in enumerate(focus[-12:]):
        raw = raw.strip()
        if not raw or SENSITIVE.search(raw) or RECAP.search(raw) or re.search("假装|扮演|演一下", raw):
            continue
        gist = re.split(r"[。！？?\n]", raw)[0][:48]
        if not gist or len(gist) < 3:
            continue
        theme = topic(gist)
        if gist in groups[theme]:
            continue
        groups[theme].append(gist)
        ids.append(str(i))
    parts = [name + " · " + "、".join(items[-3:]) for name, items in groups.items()]
    return Recall(
        "这段对话里，你提到了这些内容。\n" + "\n".join(parts)
        if parts
        else "当前没有可以回顾的对话内容。",
        ids,
        "L1 话题",
    )


class LifeMemory:
    """L1 is a session view. L2 and L3 share a store with provenance and cascading removal."""

    def __init__(self, folder):
        root = Path(folder)
        root.mkdir(parents=True, exist_ok=True)
        self.mem = PatchMemory(PatchStore(root / "episodes.sqlite3"))
        self.cues = CueIndex(features, grams)
        self.file = root / "associations.pt"
        self.index = (
            torch.load(self.file, weights_only=True, map_location="cpu") if self.file.exists() else None
        )

    def close(self):
        self.mem.store.close()

    def rows(self, kind):
        return [
            Patch.from_row(r)
            for r in self.mem.store.conn.execute(
                "SELECT * FROM patches WHERE scope='web' AND status='active' AND type=? ORDER BY rowid",
                (kind,),
            )
        ]

    def remember(self, text, today=None, explicit=False, *, users=()):
        text = text.strip()
        today = today or date.today()
        if not text or len(text) > 1200 or SENSITIVE.search(text):
            return []
        original = text
        old_like = None
        if not explicit:
            if DENY.fullmatch(text):
                return []
            old_like = prior_preference(text, users)
            text = CORRECTION.sub("", text)
            moved = relocation(text, users)
            if moved:
                text = text.replace("把它", "把" + moved[0], 1)
            elif re.search("把它(?:挪|放|移|搬|收)", text):
                return []
            if SENSITIVE.search(text):
                return []
        if not explicit and (
            ASK.search(text)
            or UNCERTAIN.search(text)
            or not (REPORT.search(text) or DAY.match(text))
            or re.search(
                "我不知道|没听懂|没明白|忘记了|我想问|我从没说|我可以|我能|我会不会|我想学|我打算|我想知道|能告诉我|我想要|我需要|我没说|我错了|我不懂|我想让|我想你|我们聊|我刚才说|我昨天说",
                text,
            )
        ):
            return []
        if (
            not explicit
            and not preference(text)
            and not re.search(
                r"了|过|去|叫|喜欢|在|是|住|偏好|习惯|负责|最近|正在|名字|放|改|工作|学习|练习|阅读|见|今天|昨天|昨晚|前天|早上|晚上",
                text,
            )
        ):
            return []
        existing = self.rows("episode")
        added = []
        day = today
        for part in re.split(
            r"[。；;！\n]|[，,](?=(?:我)?(?:今天|昨天|前天|昨晚|今早|上午|下午|中午|早上|晚上))", text
        ):
            part = part.strip()
            if len(part) < 3:
                continue
            if not explicit and re.search(
                "^(?:今天|昨天|前天|最近|今早|上午|下午|晚上)?(?:他|她|小[一-龥]|同事|朋友|我(?:朋友|同事|妈妈|爸爸|弟弟|妹妹|哥哥|姐姐))",
                part,
            ):
                continue
            when = day_for(part, today)
            if DAY.search(part) and not when:
                continue
            if when:
                day = when
            if day > today:
                continue
            gist = DAY.sub(
                lambda m: {"昨晚": "晚上", "今早": "早上", "昨早": "早上", "今晚": "晚上"}.get(m[0], ""),
                part,
            ).strip(" ，,")
            if not gist:
                continue
            theme = topic(gist)
            if (
                old_like
                and old_like != gist
                and existing
                and existing[-1].gist == old_like
                and existing[-1].time_ref == day.isoformat()
            ):
                self.forget(existing[-1].patch_id)
                existing.pop()
            if any(e.time_ref == day.isoformat() and e.gist == gist[:160] for e in existing):
                # A -> not A -> A on one day is a new update, even if the sentence repeats.
                pref = preference(gist)
                prior = statements(existing, pref[0]) if pref else []
                if not prior or prior[-1][1] == pref[1] or prior[-1][0].time_ref != day.isoformat():
                    continue
            # A direct correction replaces a previous version of the same fact.
            slot = re.match(
                r"(?:更正[，,:：]?)?(我叫|我的名字是|我住在|我的.{1,10}叫|.{1,10}项目(?:的)?预算(?:是|改为))",
                gist,
            )
            key = re.sub("改为$", "是", slot[1]) if slot else ""
            if key == "我的名字是":
                key = "我叫"
            if key:
                for old in existing:
                    if old.metadata.get("slot") == key:
                        self.forget(old.patch_id)
                existing = self.rows("episode")
            ref = uuid4().hex
            ep = self.mem.remember_episode(
                scope="web",
                gist=gist[:160],
                details=[original if original != text else part],
                time_ref=day.isoformat(),
                source_refs=[ref],
                theme=theme,
                cues=[theme, day.isoformat()],
                metadata={"slot": key, "source": "user"},
            )
            added.append(ep["episode_id"])
            existing.append(self.mem.store.get(ep["episode_id"]))
        return added

    def forget(self, pid):
        row = self.mem.store.get(pid)
        if not row or row.scope != "web" or row.type != "episode" or row.status != "active":
            return False
        deleted = self.mem.forget(pid, reason="web")
        # Retain only tombstones. Don't leave deleted personal text in patch columns.
        for key in deleted:
            self.mem.store.update(
                key, gist="", content="", cues=[], entities=[], metadata={}, time_ref=""
            )
        self.cues.reset()
        self.index = None
        self.file.unlink(missing_ok=True)
        return True

    def consolidate(self):
        groups = defaultdict(list)
        for e in self.rows("episode"):
            groups[(e.time_ref, e.metadata["theme"])].append(e)
        existing = {(c.time_ref, c.metadata["theme"]): c for c in self.rows("concept")}
        changed = 0
        for (day, theme), eps in groups.items():
            refs = [r for e in eps for r in e.source_refs]
            old = existing.get((day, theme))
            if old and set(refs) == set(old.source_refs):
                continue
            if old:
                self.mem.forget(old.patch_id, cascade=False, reason="superseded")
                self.mem.store.update(old.patch_id, gist="", content="")
            summary = "、".join(dict.fromkeys(e.gist[:36] for e in eps[-4:]))
            c = self.mem.add_concept(
                scope="web",
                gist=f"{theme} · {summary}",
                theme=theme,
                episodes=[e.patch_id for e in eps],
                source_refs=refs,
                cues=[day, theme],
            )
            self.mem.store.update(c.patch_id, time_ref=day)
            changed += 1
        return changed

    def examples(self):
        concepts = self.rows("concept")[-128:]
        return [
            (
                c.patch_id,
                c.gist,
                [
                    e.gist
                    for e in self.mem.expand(c.patch_id, scope="web")["patches"]
                    if e.type == "episode"
                ],
            )
            for c in concepts
        ]

    @staticmethod
    def fit_index(examples):
        # Fit a local linear associative retrieval head, never a free-form fact generator.
        texts, labels = [], []
        for i, (_, gist, items) in enumerate(examples):
            for s in [gist, *items[-4:]]:
                texts.append(s)
                labels.append(i)
        x = features(texts)
        y = torch.nn.functional.one_hot(torch.tensor(labels), len(examples)).float()
        w = x.T @ torch.linalg.solve(x @ x.T + 0.06 * torch.eye(len(x)), y)
        return dict(ids=[t[0] for t in examples], weights=w, rows=len(x))

    def publish(self, values):
        if values["ids"] != [c.patch_id for c in self.rows("concept")[-128:]]:
            return False
        tmp = self.file.with_suffix(".tmp")
        torch.save(values, tmp)
        tmp.replace(self.file)
        self.index = values
        return True

    def recall(self, text, today=None):
        day = day_for(text, today or date.today())
        if requested(text):
            result = response(text, self.rows("episode"))
            return (
                Recall(*result, "L2 偏好")
                if result
                else Recall("我没找到你对这个对象明确表达过的偏好。", [], "无记录")
            )
        if not ASK.search(text) and not re.search("记不记得|找找|回想|以前聊|之前说过|昨天的事", text):
            return None
        if re.search(
            "如果|假如|假设|假装|举例|而是|不是.*是|没有.*是|[。！].+?[?？]|帮我写|给我写|怎么做|如何做",
            text,
        ):
            return None
        if triggers(text, day):
            records, faded = self.cues.query(text, self.rows("episode"), today or date.today(), day)
            if faded:
                return Recall(
                    "这段记忆有些模糊。还记得地点、同行的人或一件特别的事吗？也可以明确让我查记录。",
                    [],
                    "L2 需要线索",
                )
            if not records:
                return Recall("没找到符合这些线索的经历。还记得其他细节吗？", [], "无记录")
            lines = [f"{e.time_ref} · {e.gist}" for e in records]
            title = (
                "同一时段有多条记录，暂时无法确定是哪一条。"
                if len(records) > 1
                else "你当时提到过这件事。"
            )
            return Recall(title + "\n" + "\n".join(lines), [e.patch_id for e in records], "L2 线索")
        dated = bool(
            day
            and re.search(
                "我(?:昨天|今日|今天|昨晚|前天|大前天|昨日|今早|做|去|干|在|忙|说|都|还|有|和|把|吃|玩|看|学|大概)|回顾|日程|干了|做过|做了|经历|发生|干嘛|活动|回忆|复盘",
                text,
            )
        )
        personal = bool(
            re.search(
                "我的名字|我叫|我.{0,3}喜欢|我住|我的.{1,8}叫|我之前|我刚才|我最近|我的.{0,10}在哪|记得我|我说过|记不记得|上次|以前|前几天|我的偏好|我平时|我的爱好|之前.{0,12}(放|说|聊)|我把.{1,14}放",
                text,
            )
        )
        if not dated and (
            not personal
            or DAY.search(text)
            or re.search(
                "刚才|刚刚|原来|改为|上面|不是|想干什么|想做什么|[？?].+[？?]|[，,].{1,30}[？?]", text
            )
        ):
            return None
        if re.search("上文|刚才说|上一句|刚才我们|刚刚聊", text) and not day:
            return None
        episodes = self.rows("episode")
        query = grams(text)
        theme = topic(text)
        broad = bool(
            re.search("做了|干了|干嘛|干过|大概|回顾|复盘|发生|什么事|忙了|干啥|做过|日程", text)
        )
        scores = {}
        if self.index:
            vals = (features([text]) @ self.index["weights"])[0]
            scores = dict(zip(self.index["ids"], vals.tolist()))
        rank = {}
        for c in self.rows("concept"):
            for ref in c.source_refs:
                rank[ref] = scores.get(c.patch_id, 0.0)

        def match(e):
            if day and e.time_ref != day.isoformat():
                return False
            if broad and (day or "最近" in text):
                return True
            if day and re.search("去哪|去了哪|到哪", text):
                return bool(re.search("去|到|出发", e.gist))
            if "名字" in text or "我叫" in text:
                return bool(re.search("我叫|我的名字", e.gist))
            if "喜欢" in text or "爱好" in text:
                return "喜欢" in e.gist or "爱好" in e.gist
            if theme not in ("个人信息", "日常", "生活") and e.metadata["theme"] == theme:
                return True
            return bool(query & grams(e.gist))

        found = [e for e in episodes if match(e)]
        if not day and not broad and re.search("哪|找|位置", text):
            locations = [e for e in episodes if (m := MOVEMENT.fullmatch(e.gist)) and m[1] in text]
            if locations:
                found = [max(locations, key=lambda e: (e.time_ref, episodes.index(e)))]
        if not found:
            return Recall("我没有找到对应的经历记录。你可以给我一点线索吗？", [], "无记录")
        if not broad:
            found.sort(
                key=lambda e: (len(query & grams(e.gist)) + rank.get(e.source_refs[0], 0), e.created_at)
            )
        chosen = found[-5:]
        used = {e.source_refs[0] for e in chosen}
        concepts = [c for c in self.rows("concept") if set(c.source_refs).issubset(used)]
        if (
            broad
            and concepts
            and used == {ref for c in concepts for ref in c.source_refs}
            and not re.search("具体|细节|详细", text)
        ):
            lines = [f"{c.time_ref}  {c.gist}" for c in concepts]
            kind = "L3 主题"
        else:
            lines = [f"{e.time_ref}  {e.gist}" for e in chosen]
            kind = "L2 经历"
        return Recall("你之前提到过这些事。\n" + "\n".join(lines), [e.patch_id for e in chosen], kind)
