"""Independent checks for the original Chinese dialogues, without loading a model."""

import re
import runpy
import unittest
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

_DATA = Path(__file__).resolve().parents[1] / "natlife" / "situated_emotion.py"
SCENES = runpy.run_path(str(_DATA))["SCENES"]
LABELS = ("lonely", "sad", "angry", "anxious", "happy", "relieved")

# Each event must have a concrete topic shared by its title, all four turns and
# both replies. Allow everyday synonyms instead of requiring verbatim copies.
TOPICS = (
    "室友",
    "群里|约饭",
    "出差|外地.*(饭|转车)|换乘",
    "稿费|文字.*钱|写下的.*收入",
    "新家|独居|一个人住|自己.*空间",
    "演唱会|现场|喜欢的歌|放声唱",
    "团圆饭|散席|全家.*饭",
    "夜班|朋友.*睡",
    "聚会.*往事|聚会.*聊|一桌人聊|回忆|插不上话|聊.*往事",
    "周末",
    "家乡话|乡音|老乡",
    "球进|进球|看球|击掌",
    "值班|办公室",
    "散步|遛弯|邻居.*走",
    "老伴|一副碗筷|两个人一起吃晚饭",
    "画",
    "露营",
    "候补",
    "毕业|同学一起上课",
    "演出|谢幕|末场|最后一场|角色|台词",
    "爸爸|爸.*生日|生日快乐",
    "小店|店门|店租|铺租",
    "外婆",
    "牵引绳",
    "奖牌|拿牌",
    "旧书店|淘书",
    "普通朋友|好朋友",
    "外公",
    "冰雹",
    "流星雨|流星|期待.*一年.*云",
    "小说",
    "租",
    "生日会|聚会.*惊喜|当众.*生日|当众庆祝|聚一聚|庆生|生日惊喜",
    "项目",
    "交稿|稿子|赶稿",
    "宣传",
    "电钻|钻墙",
    "身材|胖瘦",
    "退款|客服",
    "插队|排.*队|排.*前面|排.*前头",
    "聊天",
    "排班|排.*班|批.*假|请.*假",
    "弟弟",
    "计分|怎么算分|比赛.*算法",
    "唱歌|年会|唱.*调|唱准",
    "面试|面完",
    "录用|新城市|陌生城市|外地",
    "报平安|家.*到家|平安消息",
    "附件|附文件",
    "领养|小猫",
    "高速",
    "明天聊|明天.*聊|朋友.*聊",
    "婚礼|姐结婚",
    "相机",
    "天花板|师傅.*漏水",
    "末班车|最后一班车",
    "路考|重考",
    "草莓|窗台",
    "妈妈",
    "明信片",
    "五十米",
    "一百|百元",
    "翠鸟",
    "语音|消息.*妈妈",
    "喜欢我|喜欢你",
    "做的菜|做.*菜|光盘|菜.*精光",
    "猫",
    "备份",
    "误会|误解",
    "欠款|欠.*钱|债|最后一笔",
    "坐反|坐错|车.*方向",
    "暴雨|大雨|雨.*到家|雨.*平安",
    "加班",
    "水管|漏水",
    "装修",
)

# The two readings of a shared event need different responses. These are
# situation-specific details of the speaker's concern, not emotion keywords.
FOCUS = {
    "室友": {"lonely": "回.*应|闲话", "sad": "告别|收了尾"},
    "群里": {"lonely": "孤零零|近一点", "angry": "窝火|应你一声"},
    "出差": {"lonely": "饭", "anxious": "换乘|转车"},
    "稿费": {"lonely": "报.*喜|有人", "happy": "收入|挣到"},
    "新家": {"lonely": "夜|晚上", "relieved": "睡|作息"},
    "演唱会": {"lonely": "分享|一块儿", "happy": "放声|放开"},
    "团圆饭": {"lonely": "冷清|多待", "relieved": "恋爱|对象"},
    "露营": {"sad": "盼|期待", "angry": "路上|出门"},
    "候补": {"sad": "失落|难过", "anxious": "接着等|等录取.*准信"},
    "毕业": {"sad": "同学", "happy": "快乐|喜事"},
    "演出": {"sad": "角色", "relieved": "忘词|台词"},
    "爸爸": {"sad": "祝福|生日快乐", "angry": "别人的|全家人"},
    "小店": {"sad": "心思|舍得", "relieved": "租"},
    "房东": {"angry": "一年", "anxious": "生活|剩下"},
    "生日会": {"angry": "当众", "happy": "惦记|放在心上"},
    "项目": {"angry": "商量|知情", "relieved": "费力|累"},
    "交稿": {"angry": "问", "anxious": "写不?完"},
    "年会": {"anxious": "音|跑调", "happy": "愿望|兴奋"},
    "面试": {"anxious": "最后", "relieved": "过去了|告一段落"},
    "录用": {"anxious": "没底|忐忑", "happy": "新城市"},
    "路考": {"happy": "自驾|兜风", "relieved": "再考|重考"},
}


def _plain(text):
    return re.sub(r"[^\u4e00-\u9fff]", "", text)


class SituatedEmotionTests(unittest.TestCase):
    def test_schema_and_lengths(self):
        self.assertIsInstance(SCENES, tuple)
        for scene in SCENES:
            self.assertIsInstance(scene, tuple)
            self.assertEqual(len(scene), 4)
            label, event, inputs, replies = scene
            with self.subTest(label=label, event=event):
                self.assertIn(label, LABELS)
                self.assertIsInstance(inputs, tuple)
                self.assertIsInstance(replies, tuple)
                self.assertEqual((len(inputs), len(replies)), (4, 2))
                for text in (event, *inputs, *replies):
                    self.assertIsInstance(text, str)
                    self.assertTrue(_plain(text))
                    self.assertEqual(text.strip(), text)
                    self.assertNotRegex(text, r"[\r\n\t]")
                self.assertLessEqual(len(event), 30)
                for text in inputs:
                    self.assertLessEqual(len(text), 65)
                for text in replies:
                    self.assertGreaterEqual(len(_plain(text)), 15, text)
                    self.assertLessEqual(len(text), 40, text)

    def test_balance_and_unique_text(self):
        counts = Counter(label for label, *_ in SCENES)
        self.assertEqual(counts, {label: 16 for label in LABELS})
        keys = [(label, event) for label, event, *_ in SCENES]
        self.assertEqual(len(keys), len(set(keys)))
        lines = [_plain(t) for _, _, us, rs in SCENES for t in us + rs]
        self.assertEqual(len(lines), len(set(lines)))

    def test_cross_emotion_coverage(self):
        by_event = defaultdict(set)
        for label, event, *_ in SCENES:
            by_event[event].add(label)
        shared = [labels for labels in by_event.values() if len(labels) > 1]
        self.assertGreaterEqual(len(shared), 12)
        for pair in combinations(LABELS, 2):
            self.assertTrue(any(set(pair) <= labels for labels in shared), pair)

    def test_topic_stays_with_every_paraphrase_and_reply(self):
        for label, event, inputs, replies in SCENES:
            with self.subTest(label=label, event=event):
                topics = [topic for topic in TOPICS if re.search(topic, event)]
                self.assertTrue(topics)
                texts = inputs + replies
                self.assertTrue(
                    any(all(re.search(topic, text) for text in texts) for topic in topics),
                    [(topic, [t for t in texts if not re.search(topic, t)]) for topic in topics],
                )

    def test_replies_distinguish_shared_events(self):
        counts = Counter(event for _, event, *_ in SCENES)
        for label, event, _, replies in SCENES:
            if counts[event] == 1:
                continue
            with self.subTest(label=label, event=event):
                matching = [focus for key, focus in FOCUS.items() if key in event]
                self.assertEqual(len(matching), 1)
                readings = matching[0]
                for reply in replies:
                    compatible = {k for k, cue in readings.items() if re.search(cue, reply)}
                    self.assertEqual(compatible, {label}, reply)

    def test_varied_phrasing_and_tone(self):
        for label in LABELS:
            inputs = [t for k, _, us, _ in SCENES if k == label for t in us]
            self.assertTrue(any(len(t) <= 15 for t in inputs), label)
            self.assertTrue(any(len(t) >= 25 for t in inputs), label)
            self.assertTrue(any(re.search("没|不|别", t) for t in inputs), label)
            self.assertTrue(any(re.search("却|倒|以为|但|可|反而", t) for t in inputs), label)
        replies = [t for *_, rs in SCENES for t in rs]
        for reply in replies:
            self.assertNotRegex(reply, "你必须|你应该|别想太多|一切都会好|作为人类|[？?]$")
        for start in (True, False):
            phrases = Counter(_plain(t)[:5] if start else _plain(t)[-5:] for t in replies)
            self.assertLessEqual(max(phrases.values()), 3)


if __name__ == "__main__":
    unittest.main()
