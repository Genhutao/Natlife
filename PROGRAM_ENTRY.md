# 入门程序对话入口

2026-12-27。真实聊天日志里，“写个简单的C++的hellow world代码”接的是通用对话元模型，结果退回“我还没完全跟上”。仓库中已经训练好的 `n1_program_sketch_factors` 能正确识别并生成入门代码，但此前没有接入网页。

## 本轮接线

- 把 `n1_program_sketch_factors` 作为可选模型专家接入 `dialogue_web`，参数为 `--program-sketch n1_program_sketch_factors`。
- 每段会话维护独立的四字段程序状态：语言、任务、次数、当前/较早上下文。它允许“那换成 Python 呢”“改成输出三遍”“刚才那个是什么编程语言”“你真运行过这段代码吗”等依赖前文的追问。
- 非程序输入会把当前程序移到较早槽位；跨日清空短时槽位。程序生成由冻结的神经写入器完成，状态转换由冻结的编辑头完成；接入层只显示结构化结果与诚实的执行状态。
- 没有接入解释器时不声称已运行或验证；`executed/compiled/verified` 均明确为 `false`。

## 实测

隔离网页连续输入：

```text
写个简单的C++的hellow world代码
=> #include <stdio.h>

int main() {
    constexpr char message[] = "Hello, World!";
    puts(message);
    return 0;
}

刚才那个是什么编程语言
=> 刚才那段代码是 C++。

那换成 Python 呢
=> print("Hello, World!")

改成输出三遍
=> for _ in range(3):
    print("Hello, World!")

你真运行过这段代码吗
=> 没有。我只生成了代码文本，没有实际编译或运行，不能把这当成已验证结果。

写个Python快速排序
=> 这道题超出我当前能可靠独立生成的入门程序范围。……不能把这类难题当作已会做。
```

测试 `tests/test_program_sketch_session.py` 覆盖 C++ Hello World、跨语言改写、次数改写、语言回查、诚实说明和超范围拒绝。模型输出是冻结的初学程序课程，不是高难独立编程成绩。当前没有证据支持高难题 90% 目标；`program_align` 的封存高难题仍保留空提交与错误，不能把该入口的简单题通过率混入独立完成率。
