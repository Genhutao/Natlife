"""Local temporal recall demo. Only dates and the neural weight matrix survive between turns."""

import argparse
import json
from datetime import date, timedelta

import torch

from .trace_memory import Timeline, load_timeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="n1_contrast")
    parser.add_argument("--day", type=date.fromisoformat, default=date.today())
    opt = parser.parse_args()
    torch.set_num_threads(3)
    clock = opt.day
    memory = Timeline(load_timeline(opt.name))
    print("逐行写入经历，/q 加问题回忆，/days 加非负整数模拟时间，/clear 重置，/exit 退出。")
    while True:
        try:
            line = input(f"{clock.isoformat()}> ").removeprefix("\ufeff").strip()
        except EOFError:
            break
        if not line:
            continue
        if line == "/exit":
            break
        try:
            if line == "/clear":
                memory.state = None
                clock = opt.day
            elif line.startswith("/days "):
                gap = int(line[6:])
                if gap < 0:
                    raise ValueError("不能倒转时间")
                clock += timedelta(days=gap)
            elif line.startswith("/q "):
                print(json.dumps(memory.recall(line[3:], clock), ensure_ascii=False))
            elif line.startswith("/"):
                raise ValueError("未知命令")
            else:
                memory.record(line, clock)
                print("已处理第", memory.state.count, "条输入。")
        except (ValueError, OverflowError) as exc:
            print(exc)


if __name__ == "__main__":
    main()
