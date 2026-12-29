from natlife.translation_distill import (
    back_overlap,
    clean_translation,
    generate,
    preserves_subject,
    stable_part,
    valid_target,
)


class FakeClient:
    def __init__(self):
        self.calls = []

    def chat(self, messages, *, max_tokens=80, temperature=0.0):
        self.calls.append((messages, max_tokens, temperature))
        prompt = messages[-1]["content"]
        if "翻译成日语" in prompt:
            source = prompt.rsplit("\\n", 1)[-1]
            return "「こんにちは」" if source == "你好" else "これはテストです。"
        if "翻译成英语" in prompt:
            return "Hello" if "你好" in prompt else "This is a test."
        if "翻译成中文" in prompt:
            return "你好" if ("こんにちは" in prompt or "Hello" in prompt) else "这是测试"
        return ""


def test_output_cleaning_and_target_scripts():
    assert clean_translation("```text\n译文：Hello\n```") == "Hello"
    assert clean_translation("「こんにちは」") == "こんにちは"
    assert valid_target("ja", "こんにちは") and valid_target("ja", "今日は疲れました。")
    assert not valid_target("ja", "Hello")
    assert valid_target("en", "Hello there.") and not valid_target("en", "こんにちは")
    assert not valid_target("en", "翻译成英语：Hello")
    assert not valid_target("ja", "こんにちは\n说明")


def test_back_translation_overlap_and_split_are_deterministic():
    assert back_overlap("你好", "你好。") == 1.0
    assert back_overlap("我今天很累", "今天我很累") > 0.3
    assert back_overlap("我今天很累", "外面下着雨") < 0.2
    assert stable_part("translation", "ja", "你好") == stable_part("translation", "ja", "你好")
    assert stable_part("translation", "ja", "你好") in ("train", "dev")


def test_generation_keeps_only_checked_rows_and_public_report_is_redacted(tmp_path):
    out, report = tmp_path / "private.jsonl", tmp_path / "public.json"
    info = generate(FakeClient(), out, report, min_overlap=0.2)
    assert out.is_file() and report.is_file()
    rows = [line for line in out.read_text("utf-8").splitlines() if line.strip()]
    assert len(rows) == info["accepted"] and len(rows) > 0
    public = report.read_text("utf-8")
    assert "你好" not in public and "こんにちは" not in public and "Hello" not in public
    assert info["rejected"]["back_translation_mismatch"] > 0
    assert sum(info["by_language_part"].values()) == info["accepted"]


def test_subject_swaps_are_rejected_even_when_overlap_is_high():
    assert preserves_subject("你还记得我说过的话吗", "你还记得我说过的话吗")
    assert not preserves_subject("你还记得我说过的话吗", "你说的话还记得吗")
    assert not preserves_subject("你刚才说什么", "我说了什么")
    assert preserves_subject("请把窗户打开", "请打开窗户")
