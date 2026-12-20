"""Exercise autonomous steps and test opt-in persistence in a fresh Chromium profile."""

import argparse
import json
from pathlib import Path

from playwright.sync_api import sync_playwright


def check(port):
    address = f"http://127.0.0.1:{port}/"
    runs = []
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            context = browser.new_context(viewport={"width": 1190, "height": 850})
            page = context.new_page()
            page.on("pageerror", lambda x: errors.append(str(x)))

            def visit():
                page.goto(address)
                page.wait_for_selector("#status:not(.off)")
                page.locator("#run:enabled").wait_for()
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")

            def stored():
                return page.evaluate("localStorage.getItem('n1.gauge.v1')")

            def episode(case="incorrect_gauge"):
                page.select_option("#exercise", case)
                page.click("#run")
                page.locator("#stop:enabled").wait_for()
                page.locator("#worldstate").filter(has_text="第 1 步").wait_for()
                first = page.inner_text("#worldstate")
                page.locator("#run:enabled").wait_for(timeout=30000)
                final = page.inner_text("#worldstate")
                assert "已成功" in final and "N1" in final, final
                runs.append(dict(case=case, first=first, last=final, learned=page.inner_text("#learnt")))
                assert not page.inner_text("#alert")
                print(runs[-1], flush=True)
                return first

            visit()
            assert stored() is None
            assert "尝试启动" in episode()
            assert stored() is None
            page.check("#keepgauge")
            assert list(json.loads(stored()).values())[0][1] == 1
            assert "尝试启动" in episode()
            assert list(json.loads(stored()).values())[0][1] == 2
            page.set_viewport_size({"width": 390, "height": 850})
            visit()
            page.locator("#learned").filter(has_text="1 个参数").wait_for()
            assert page.is_checked("#keepgauge")
            assert "核对记录" in episode()
            assert "核对记录" in episode("repaired_gauge")
            page.locator("#forget").click()
            page.locator("#learned").filter(has_text="0 个参数").wait_for()
            assert json.loads(stored()) == {}
            assert "尝试启动" in episode()
            page.uncheck("#keepgauge")
            assert stored() is None
            visit()
            page.locator("#learned").filter(has_text="0 个参数").wait_for()
            assert not page.is_checked("#keepgauge")
            assert not errors, errors
        finally:
            browser.close()
    (Path(__file__).parent / "adapters" / f"gauge_browser_{port}.json").write_text(
        json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18100)
    check(**vars(parser.parse_args()))
