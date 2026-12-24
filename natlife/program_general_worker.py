"""Bind the repository's original offline worker to a standalone development suite."""

import ast
import importlib
import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import psutil

from .construct_eval import clean
from .program_semantic_fit import check


def admission(source):
    """Strictly admit a single solve function in this course's small Python subset."""
    if not source.strip():
        return "missing"
    if len(source) > 32768 or not clean(source):
        return "syntax"
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return "shape"
    fn = tree.body[0]
    if (fn.name != "solve" or fn.decorator_list or fn.returns or fn.args.defaults or fn.args.kwonlyargs
            or fn.args.vararg or fn.args.kwarg or fn.args.posonlyargs or any(x.annotation for x in fn.args.args)
            or [x.arg for x in fn.args.args] != ["n", "edges", "s", "t", "k"]):
        return "signature"
    for node in ast.walk(fn):
        if isinstance(node, ast.ImportFrom):
            if (node.module != "heapq" or node.level or
                    any(x.name not in {"heappop", "heappush"} or x.asname for x in node.names)):
                return "unsupported"
        if isinstance(node, (ast.Import, ast.ClassDef, ast.Lambda, ast.Global, ast.Nonlocal)):
            return "unsupported"
        if isinstance(node, ast.Attribute) and node.attr not in {"append", "get", "items", "pop"}:
            return "unsupported"
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                continue
            if not isinstance(node.func, ast.Name) or node.func.id not in {"range", "int", "heappop", "heappush"}:
                return "unsupported"
    return "requires_judge"


def worker():
    # wasm_judge eagerly imports the original benchmark data for its separate
    # CLI. Keep those modules unloaded here. Its Worker, check(), timeout and
    # strict output equality are used unchanged. Only admission is local.
    guard = {__package__ + ".code_challenge": SimpleNamespace(TASKS=None, parse=admission, prompt=None),
             __package__ + ".code_oracles": SimpleNamespace(examples=None)}
    check(not any(name in sys.modules for name in guard), "use a fresh development process")
    with patch.dict(sys.modules, guard):
        module = importlib.import_module(".wasm_judge", __package__)
    check(module.TASKS is None and module.examples is None and module.parse is admission,
          "unexpected benchmark binding")
    return module


def rss_mib():
    proc = psutil.Process()
    total = 0
    for p in [proc] + proc.children(recursive=True):
        try:
            total += p.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return round(total / 1048576, 1)


@contextmanager
def browser(module):
    from playwright.sync_api import sync_playwright

    version = json.loads((module.ASSETS / "package.json").read_text(encoding="utf8"))["version"]
    check(version == "0.27.7", "unexpected Pyodide version")
    with sync_playwright() as pw:
        headless = pw.chromium.launch(args=["--disable-gpu", "--disable-background-networking"])
        try:
            control = module.execute(headless, "def solve(x):\n    return x*x", [[7]])
            check(control == {"data": [{"value": 49}]}, "worker control failed")
            yield headless
        finally:
            headless.close()
