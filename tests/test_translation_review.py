from natlife.translation_review import reviewed_target, review
import json


class FakeReviewer:
    def __init__(self, fail=False):
        self.fail = fail

    def chat(self, messages, *, max_tokens=80, temperature=0.0):
        prompt = messages[-1]["content"]
        if self.fail:
            return "这是错误的语言"
        if "翻译成日语" in prompt:
            return "こんにちは"
        if "翻译成英语" in prompt:
            return "Hello"
        if "翻译成中文" in prompt:
            return "你好"
        return ""


def test_reviewer_requires_valid_target_and_backtranslation():
    ok = reviewed_target(FakeReviewer(), "你好", "ja", min_overlap=0.3)
    assert ok is not None and ok[0] == "こんにちは" and ok[2] == 1.0
    assert reviewed_target(FakeReviewer(fail=True), "你好", "ja", min_overlap=0.3) is None


def test_review_falls_back_to_validated_qwen_row(tmp_path):
    src = tmp_path / "v2.jsonl"
    row = dict(messages=[{"role": "user", "content": "翻译"}], target="こんにちは",
               meta=dict(source="你好", target_language="ja", back_translation="你好",
                         back_overlap=1.0, part="train", family="translation"))
    src.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    out, report = tmp_path / "v3.jsonl", tmp_path / "v3.json"
    info = review(FakeReviewer(fail=True), src, out, report, min_overlap=0.3)
    assert info["accepted"] == 1 and info["qwen_fallback"] == 1 and info["gemma_selected"] == 0
    saved = json.loads(out.read_text("utf-8").splitlines()[0])
    assert saved["target"] == "こんにちは" and saved["meta"]["fallback_qwen"] is True
