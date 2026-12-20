"""Exercise the real local Galaxy chat page in a fresh, memory-off browser."""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

CASES = [
    ["你好喵", "你爱我吗", "回答我呀"],
    ["可以当我的情感伙伴吗", "你可以理解我的话吗", "你回答能或者不能就行"],
    ["请你扮演一只小猫。", "喜欢我嘛喵", "！", "没让你回来呀", "不演了"],
    ["喜欢我嘛喵", "！", "没让你回来呀", "换个话题，三加五等于多少？"],
    ["嗨！", "你是真的喜欢我嘛？", "你会不会想我呀？", "那你有自己的情绪吗？"],
    ["你能看到我家里的沙发吗？", "只回答能还是不能", "你能用中文聊天吗？", "请只说能或不能。"],
    ["请扮演一名骑士。", "你喜欢我呀？", "哇！！", "我没有让你退出角色呀", "别演了"],
    ["我把画笔放在窗台。", "我把它挪到抽屉。", "现在去哪找它？"],
]


def main():
    results = []
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for series in CASES:
            page = browser.new_page(viewport={"width": 1000, "height": 786})
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.add_init_script("""sessionStorage.setItem('galaxy-tab-v1',JSON.stringify({
                turns:[],memory:false,rounds:'2',temp:'0',limit:'128'
            }))""")
            page.goto("http://127.0.0.1:18082/")
            page.wait_for_selector("#status.online", timeout=65000)
            assert not page.is_checked("#memory")
            turns = []
            for i, q in enumerate(series, 1):
                page.fill("#input", q)
                page.press("#input", "Enter")
                page.wait_for_selector(f"article:nth-of-type({i}) .actions:visible", timeout=90000)
                t = page.evaluate("JSON.parse(sessionStorage.getItem('galaxy-tab-v1')).turns.at(-1)")
                assert t["user"] == q and t["private"] and t["assistant"] and not t["incomplete"]
                row = dict(
                    question=q,
                    reply=t["assistant"],
                    source=t.get("source"),
                    acting=page.is_visible("#role"),
                )
                print(q, row["reply"], row["source"], row["acting"], flush=True)
                turns.append(row)
            results.append(turns)
            page.close()
        browser.close()
    assert not errors, errors
    Path("natlife/results/web_interaction.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
