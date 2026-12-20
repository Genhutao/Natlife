"""Interactive, tensor-only N1 memory experiment. No generation fallback or prompt builder."""

import argparse
import json

import torch

from .concept_eval import expert_usage, load
from .concept_train import ROOT, pack, tokenizer


class Session:
    def __init__(self, model, capacity=256):
        self.model = model.eval()
        self.capacity = capacity
        self.clear()

    def clear(self):
        self.state = None
        self.turn = 0

    @torch.inference_mode()
    def record(self, text):
        ids, lengths = pack([text])
        self.state = self.model.remember(ids[:, None], lengths[:, None], self.state, limit=self.capacity)
        self.turn += 1

    @torch.inference_mode()
    def predict(self, q, ablate=""):
        if self.state is None:
            raise ValueError("record at least one turn")
        out = self.model(*pack([q]), memory=self.state, ablate=ablate)
        size = self.state.key.size(1)

        def source(field):
            i = int(out[field][0].argmax())
            return self.turn - size + i + 1 if i < size else None

        return dict(
            token=tokenizer().decode([int(out["logits"][0].argmax())]),
            focus=source("focus"),
            first=source("first"),
            second=source("second"),
            gates=[round(float(x), 3) for x in out["decisions"][0].sigmoid()],
            experts=expert_usage(self.model, out),
            **(
                dict(third=source("third"), support=out["support"][0].sigmoid().tolist())
                if "support" in out
                else {}
            ),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="n1_mixture")
    opts = parser.parse_args()
    torch.set_num_threads(3)
    from .utterance import load_decoder, speak

    path = ROOT / "adapters" / (opts.name + ".pt")
    s = Session(load(path))
    voice = ROOT / "adapters" / "n1_voice.pt"
    decoder = None
    if opts.name == "n1_mixture" and voice.is_file():
        decoder = load_decoder(voice, path)
        print("/say 加问题生成一句话，/reflect 预测空闲时的表达。")
    print(
        "输入陈述写入概念记忆，输入 /q 加问题预测下一个词。/idle 预测空闲动作。/clear 清空，/exit 退出。"
    )
    while True:
        try:
            line = input("> ").removeprefix("\ufeff").strip()
        except EOFError:
            break
        if not line:
            continue
        if line == "/exit":
            break
        if line == "/clear":
            s.clear()
            continue
        try:
            if line.startswith("/say ") or line == "/reflect":
                if decoder is None:
                    raise ValueError("需要 n1_mixture 和对应的 n1_voice 权重")
                q = None if line == "/reflect" else line[5:]
                print(json.dumps(dict(**speak(decoder, s, q), **s.predict(q)), ensure_ascii=False))
            elif line == "/idle":
                print(json.dumps(s.predict(None), ensure_ascii=False))
            elif line.startswith("/q "):
                print(json.dumps(s.predict(line[3:]), ensure_ascii=False))
            elif line.startswith("/"):
                raise ValueError("没有这个命令")
            else:
                s.record(line)
                print(f"已写入第 {s.turn} 轮")
        except ValueError as e:
            print(e)


if __name__ == "__main__":
    main()
