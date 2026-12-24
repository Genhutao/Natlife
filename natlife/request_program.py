"""A typed program is a proposal. Parsing and remembering it never run it.

Only tags from the neural reader are instructions. Number spans are lossless
operands. Execution uses the existing learned column transitions and verifies
each primitive separately. No evaluation of user-provided source code.
"""

from dataclasses import dataclass
from fractions import Fraction

from .quantity_digits import parse_number, spell

SIGNS = {
    "plus": "+",
    "minus": "−",
    "times": "×",
    "split": "÷",
    "power": "^",
    "open": "(",
    "close": ")",
    "square": "²",
    "cube": "³",
    "negative": "−",
    "positive": "+",
    "percent": "%",
}
RANK = {"plus": 1, "minus": 1, "times": 2, "split": 2, "negative": 3, "positive": 3, "power": 4}
POSTFIX = ("square", "cube", "percent")


class Incomplete(ValueError):
    pass


def natural(s):
    if s.isdecimal() and len(s) <= 16:
        return int(s)
    if s.endswith("万") and len(s) > 1:
        n = parse_number(s[:-1])
        if n is not None:
            return n * 10000
    n = parse_number(s)
    if n is None:
        raise Incomplete
    return n


def rational(s):
    if "." not in s:
        return Fraction(natural(s))
    left, sep, right = s.partition(".")
    if not left or not right or not sep or "." in right or len(right) > 8:
        raise Incomplete
    return Fraction(natural(left)) + Fraction(natural(right), 10 ** len(right))


def show(n, form="plain"):
    if n.denominator == 1:
        integer = n.numerator
        if form == "chinese" and abs(integer) <= 9999:
            return ("负" if integer < 0 else "") + spell(abs(integer))
        return str(integer)
    den = n.denominator
    for i in range(1, 17):
        if 10**i % den == 0:
            digits = str(abs(n.numerator) * (10**i // den)).zfill(i + 1)
            return ("-" if n < 0 else "") + digits[:-i] + "." + digits[-i:]
    return f"{n.numerator}/{n.denominator}"


def operands(text, tags):
    # The translator must account for the entire expression. No borrowing
    # a number from the lead-in, skipping a group or silently clipping digits.
    if len(text) != len(tags):
        raise Incomplete
    i = 0
    started = done = False
    atoms = []
    while i < len(text):
        k = tags[i]
        if k == "out":
            if not text[i].isspace():
                if text[i].isdecimal():
                    raise Incomplete
                if started:
                    done = True
            i += 1
            continue
        if done:
            raise Incomplete
        started = True
        j = i + 1
        if k == "number":
            while j < len(tags) and tags[j] in ("number", "point"):
                j += 1
            s = "".join("." if t == "point" else c for c, t in zip(text[i:j], tags[i:j]))
            if any(c not in ".．点" and t == "point" for c, t in zip(text[i:j], tags[i:j])):
                raise Incomplete
            atoms.append(rational(s))
        else:
            if k not in SIGNS:
                raise Incomplete
            while j < len(tags) and tags[j] == "continue":
                j += 1
            if any(c.isdecimal() for c in text[i:j]):
                raise Incomplete
            atoms.append(k)
        i = j
    return atoms


@dataclass(frozen=True)
class Program:
    code: tuple
    surface: tuple
    kind: str
    previous: bool = False

    def display(self):
        out = ""
        for i, v in enumerate(self.surface):
            if isinstance(v, Fraction):
                s = show(v)
                out += ("(" + s + ")") if self.previous and i == 0 and (v < 0 or "/" in s) else s
            else:
                out += SIGNS[v]
        return out


def compile_program(text, reading, prior=None):
    atoms = operands(text, reading.tokens)
    chained = reading.act == "carry"
    if chained:
        if prior is None:
            raise LookupError("missing previous value")
        atoms = [prior, *atoms]
    return compile_atoms(atoms, chained=chained)


def compile_atoms(atoms, *, chained=False):
    """Compile typed operands and operators without evaluating any of them."""
    output = []
    stack = []
    kinds = set()
    need = True
    for v in atoms:
        if isinstance(v, Fraction):
            if not need:
                raise Incomplete
            output.append(v)
            need = False
        elif v == "open":
            if not need:
                raise Incomplete
            stack.append(v)
        elif v == "close":
            if need:
                raise Incomplete
            while stack and stack[-1] != "open":
                output.append(stack.pop())
            if not stack:
                raise Incomplete
            stack.pop()
        elif v in ("negative", "positive"):
            if not need:
                raise Incomplete
            stack.append(v)
        elif v in POSTFIX:
            if need:
                raise Incomplete
            kinds.add("power" if v != "percent" else "mixed")
            output.append(v)
        else:
            if need or v not in RANK:
                raise Incomplete
            while (
                stack
                and stack[-1] in RANK
                and (RANK[stack[-1]] > RANK[v] or (RANK[stack[-1]] == RANK[v] and v != "power"))
            ):
                output.append(stack.pop())
            stack.append(v)
            kinds.add(v)
            need = True
    if need or "open" in stack or not kinds or len(atoms) > 68:
        raise Incomplete
    return Program(
        tuple(output + stack[::-1]),
        tuple(atoms),
        next(iter(kinds)) if len(kinds) == 1 else "mixed",
        chained,
    )


def execute(machine, program):
    def unsigned(k, a, b):
        out = machine.compute(k, a, b)
        if out is None:
            raise ArithmeticError("unverified transition")
        return out

    def product(a, b):
        return (-1 if (a < 0) != (b < 0) else 1) * unsigned("times", abs(a), abs(b))

    def apply(k, a, b):
        x, y, u, v = a.numerator, a.denominator, b.numerator, b.denominator
        if k == "times":
            return Fraction(product(x, u), product(y, v))
        if k == "split":
            if not u:
                raise ZeroDivisionError
            if y == v == 1 and x % u == 0:
                return Fraction((-1 if (x < 0) != (u < 0) else 1) * unsigned("split", abs(x), abs(u)))
            return Fraction(product(x, v), product(y, u))
        if k == "power":
            if v != 1 or u < 0 or u > 16 or (x == 0 and u == 0):
                raise ArithmeticError
            out = Fraction(1)
            for _ in range(u):
                out = apply("times", out, a)
            return out
        if k not in ("plus", "minus"):
            raise ArithmeticError
        left = product(x, v) if v != 1 else x
        right = (product(u, y) if y != 1 else u) * (-1 if k == "minus" else 1)
        num = unsigned("plus" if (left < 0) == (right < 0) else "minus", abs(left), abs(right))
        return Fraction(-num if left < 0 else num, product(y, v) if v != y or y != 1 else 1)

    stack = []
    for v in program.code:
        if isinstance(v, Fraction):
            stack.append(v)
        elif v in ("positive", "negative"):
            if v == "negative":
                stack[-1] = -stack[-1]
        elif v in POSTFIX:
            stack[-1] = (
                apply("split", stack[-1], Fraction(100))
                if v == "percent"
                else apply("power", stack[-1], Fraction(2 if v == "square" else 3))
            )
        else:
            b = stack.pop()
            stack[-1] = apply(v, stack[-1], b)
    if len(stack) != 1:
        raise ArithmeticError("stack")
    return stack[0]
