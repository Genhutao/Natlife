import asyncio
from datetime import date
from types import SimpleNamespace

from natlife.galaxy_web import Prompt
from natlife.idle_evidence import ASK_REVIEW, associate
from natlife.life_memory import LifeMemory
from natlife.situated import Situated
from natlife.web_life import WebLife

DAY = date(2026, 12, 19)


def test_cues_not_echo_and_forget(tmp_path):
    m = LifeMemory(tmp_path)
    try:
        (pid,) = m.remember("昨天我在青柚书店买了本画册。", DAY)
        q = "我今天又在青柚书店看书了。"
        m.remember(q, DAY)
        m.remember("昨天我在深蓝书店看书。", DAY)
        link = associate(q, m, today=DAY)
        assert link.source == pid and not link.conflict and link.cue in q
        assert "画册" in link.describe(m) and pid[-8:] in link.describe(m)
        assert not associate("假如我在青柚书店买了本画册。", m, today=DAY)
        assert not associate("今天我在青柚书店买了什么画册？", m, today=DAY)
        assert not associate("你今天过得怎么样？", m, today=DAY)
        m.forget(pid)
        assert not link.describe(m)
    finally:
        m.close()


def test_different_preference_and_ambiguity(tmp_path):
    m = LifeMemory(tmp_path)
    try:
        (pid,) = m.remember("24天前我喜欢香菜。", DAY, explicit=True)
        assert not associate("我不喜欢香菜饺子。", m, today=DAY)
        link = associate("我现在不喜欢香菜了。", m, today=DAY)
        assert link.conflict and link.source == pid and "待确认" in link.describe(m)
        assert not associate("我现在不喜欢香菜了。", m, today=DAY, recent=[pid])
        for name in ("青柚书店买了画册", "青柚书店买了词典"):
            m.remember("昨天我在" + name, DAY)
        assert not associate("我又去了青柚书店。", m, today=DAY)
    finally:
        m.close()


def test_idle_recall_is_read_only_and_expires(tmp_path):
    async def replay():
        life = WebLife(tmp_path, None)
        life.situated = Situated()
        life.idle = SimpleNamespace(_generation=0, _foreground=asyncio.Lock(), ideas=[])
        life.work = SimpleNamespace(recent_goal="")
        try:
            (pid,) = life.memory.remember("昨天我在霜林公园画了一幅画。")
            life.situated.observe("今天我又去霜林公园了。")
            text = await life.wander(())
            assert pid[-8:] in text and "用户记录" in text
            q = "你刚才联想到了什么？"
            assert ASK_REVIEW.fullmatch(q)

            def answer():
                out = []

                async def read():
                    await life.interact(
                        Prompt(text=q, history=[], limit=128, temperature=0), "t", out.append
                    )
                    return "".join(
                        c["delta"]["content"] for item in out for c in item.get("choices", [])
                    )

                return read()

            assert await answer() == text
            assert len(life.memory.rows("episode")) == 1
            life.memory.forget(pid)
            assert "公园" not in await answer()
            life.clear_context()
            assert not life.association and not life.reviewed and not life.log
        finally:
            life.memory.close()
            life.habits.close()

    asyncio.run(replay())


def test_current_preference_with_two_changes_same_day(tmp_path):
    from natlife.preferences import preference, requested

    assert not preference("我不喜欢你")
    assert not requested("我喜欢什么？")
    assert not preference("如果我喜欢花生")
    assert not preference("我喜欢花生吗？")
    m = LifeMemory(tmp_path)
    try:
        (first,) = m.remember("我喜欢山楂。", DAY)
        (second,) = m.remember("我现在不喜欢山楂了。", DAY)
        q = "我现在还喜欢山楂吗？"
        assert m.recall(q, DAY).ids == [second]
        assert not m.recall("我现在还喜欢山楂糕吗？", DAY).ids
        (third,) = m.remember("我喜欢山楂。", DAY)
        assert third != first
        assert m.recall(q, DAY).ids == [third]
        assert not m.remember("我喜欢山楂。", DAY)
        assert m.forget(third)
        assert m.recall(q, DAY).ids == [second]
    finally:
        m.close()
