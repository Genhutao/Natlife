"""Adaptive use of the trained N1 introductory program writer.

The semantic request, operation selection and program tokens all come from
`n1_program_sketch_factors`. This adapter only maintains its four-field scene
state and renders explicit operational status. Generated code is labeled as
unexecuted; no hidden claim of compilation or runtime verification is made.
"""
from dataclasses import dataclass

import torch

from .program_sketch import EMPTY
from .program_sketch_factors import load as load_factors
from .word_inquiry import PARENT
from .word_sharing import Sharing


@dataclass(frozen=True)
class Response:
    text: str
    state: tuple
    report: dict


class Programming:
    def __init__(self, program, base):
        self.program = program
        self.base = base

    @classmethod
    @torch.inference_mode()
    def load(cls, name="n1_program_sketch_factors"):
        if name != "n1_program_sketch_factors":
            raise ValueError("unknown program sketch")
        base = Sharing.load(PARENT).reader.eval().requires_grad_(False)
        return cls(load_factors(name), base)

    @torch.inference_mode()
    def step(self, text, state=None):
        old = state or EMPTY
        request = self.program.understand(self.base, text)
        if request is None:
            # A later non-program turn moves the remembered program out of the
            # immediate slot, allowing deliberate "刚才那段" follow-ups.
            newer = (old[0], old[1], old[2], "earlier") if old[-1] == "current" else old
            return None, newer
        operation = self.program.decide(request, old)
        if operation is None:
            return None, old
        act = operation.act
        lang = operation.lang if operation.lang != "none" else old[0]
        next_state = old
        if act == "write":
            code = self.program.write(operation, request.text)
            if not code:
                return None, old
            text_out = code
            next_state = (operation.lang, operation.task, operation.count, "current")
        elif act == "identify":
            names = {"python": "Python", "cpp": "C++", "c": "C", "none": "未确定"}
            text_out = f"刚才那段代码是 {names.get(lang, '未确定')}。"
        elif act == "untested":
            text_out = "没有。我只生成了代码文本，没有实际编译或运行，不能把这当成已验证结果。"
        elif act == "need_task":
            text_out = "你想让我写什么程序？比如 Hello World，或读取两个整数并输出它们的和。"
        elif act == "need_language":
            text_out = "你想用哪一种编程语言？我目前能写入门级的 Python、C++ 和 C 小例子。"
        elif act == "missing":
            text_out = "还没有刚才的代码。先告诉我想用什么语言写什么，我再按你的修改继续说。"
        elif act == "limited":
            text_out = "这道题超出我当前能可靠独立生成的入门程序范围。我现在只做 Hello World、常量输出、两个整数的基础运算和重复打印，不能把这类难题当作已会做。"
        else:
            return None, old
        report = dict(
            event="program", intent="program_sketch", act=act,
            language=operation.lang, task=operation.task, count=operation.count,
            source=operation.source, confidence=round(operation.confidence, 6),
            executed=False, compiled=False, verified=False,
        )
        return Response(text_out, next_state, report), next_state
