"""Multi-turn browser checks. Isolated sessions use no journal or profile."""

import argparse

from playwright.sync_api import sync_playwright

from .concept_train import ROOT
from .reactivation_browser import Session


def expect(s, q, required, sources, *, forbidden=(), known=None):
    e = s.say(q)
    assert all(k in e["text"] for k in required) and not any(k in e["text"] for k in forbidden), (
        q,
        e["text"],
    )
    assert set(e["sources"]) == set(sources), (q, e["sources"], sources)
    if known is not None:
        assert e["operation"]["known"] is known
    item = s.page.locator(f'article.bubble:not(.user)[data-turn="{e["turn"]}"]').last
    item.wait_for()
    for t in sources:
        assert f"来源 #{t}" in item.locator("small").last.text_content(), (q, item.text_content())
    return e


def run(port, tag):
    if not tag.replace("_", "").isalnum():
        raise ValueError("invalid tag")
    with sync_playwright() as p:
        b = p.chromium.launch()
        try:
            s = Session(b, port, False, "deep", 1240)
            s.say("发卡在纸盒里。")
            s.say("纸盒在画室。")
            base = expect(s, "林音以为发卡在排练厅。", ("林音", "排练厅", "画室"), (1, 2, 3))
            assert base["growth"]["episodes"] == 2
            actual = expect(
                s, "那发卡实际上在哪儿？", ("画室",), (1, 2), forbidden=("排练厅",), known=True
            )
            assert actual["operation"]["concept_route"] == [1, 2]
            expect(
                s,
                "你刚才说「" + actual["text"] + "」。中间这两步是根据什么推出来的？",
                ("纸盒", "发卡", "画室"),
                (1, 2, 4),
            )
            s.say("更正一下，纸盒现在在琴房。")
            expect(s, "发卡到底在哪里？", ("琴房",), (1, 6), forbidden=("排练厅", "画室"), known=True)
            expect(s, "她以为的跟实际有什么不同？", ("琴房", "林音", "排练厅"), (1, 3, 6))
            entry = expect(s, "馆长查实后发现发卡在前厅。", ("前厅", "林音", "排练厅"), (3, 9))
            assert entry["growth"]["episodes"] == 4
            expect(s, "发卡真实位置在哪？", ("前厅",), (9,), forbidden=("画室", "琴房"), known=True)
            expect(s, "谁核实的？", ("馆长",), (9,))
            s.page.screenshot(path=str(ROOT / "adapters" / (tag + "_walk.png")))
            s.close()
            s = Session(b, port, False, "deep", 404)
            observation = expect(
                s,
                "若雪说「阿墨告诉我『林音一直以为银手链还在读书室』」。",
                ("读书室", "林音"),
                (1,),
                known=False,
            )

            def is_review(e):
                return (
                    e.get("type") == "awareness" and e.get("kind") == "commitment" and e.get("turn") == 1
                )

            check = observation.get("attention_result") or {}
            if not is_review(check):
                check = s.wait(is_review)
            assert is_review(check) and check["summary"] in s.page.locator("#mindLog").text_content()
            assert (
                check["details"]["direct"] == 0
                and check["details"]["alternatives"] == 1
                and check["sources"] == [1]
            )
            expect(s, "是谁把位置想错了？", ("林音",), (1,), forbidden=("若雪", "阿墨"))
            expect(s, "那谁告诉我的？", ("若雪",), (1,))
            expect(s, "管理员核实后发现银手链在练琴房。", ("读书室", "练琴房"), (1, 4))
            expect(s, "它实际上在哪？", ("练琴房",), (4,), known=True)
            expect(s, "林音原本以为放在哪？", ("读书室",), (1,), forbidden=("练琴房",))
            expect(s, "刚才的传话人有哪些？", ("若雪、阿墨", "林音"), (1,))
            expect(s, "若雪以为在哪里？", (), (), forbidden=("读书室", "练琴房"), known=False)
            s.page.screenshot(path=str(ROOT / "adapters" / (tag + "_nested.png")))
            s.close()
            s = Session(b, port, False, "deep", 1040)
            for i in (1, 2):
                info = expect(s, "秦安说手表在门厅。", ("门厅",), range(1, i + 1), known=False)
                assert info["growth"]["episodes"] == 0
            expect(s, "手表确定在哪儿？", ("门厅",), (1, 2), known=False)
            expect(s, "查证后发现手表在屋顶。", ("屋顶",), (4,), known=True)
            expect(s, "秦安以为手表在哪儿？", (), (), forbidden=("门厅", "屋顶"), known=False)
            expect(s, "手表确切的位置呢？", ("屋顶",), (4,), known=True)
            s.close()
            s = Session(b, port, False, "deep", 980)
            s.say("我打算整理租来的房间，能出个省事的主意吗？")
            s.say("你刚问「你现在最卡在哪儿」。可墙上不能钉钉子。你会怎么改？")
            expect(s, "换件事。桌上有16枚棋子，又摆了7枚。现在有几枚？只写数字。", ("23",), (3,))
            expect(s, "回到最开始那个打算，我当时有什么不方便的地方？", ("墙", "钉"), (1, 2))
            s.close()
            print(
                "Evidence and retention checks passed. Initial planning advice not scored.", flush=True
            )
        finally:
            b.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--tag", required=True)
    run(**vars(p.parse_args()))
