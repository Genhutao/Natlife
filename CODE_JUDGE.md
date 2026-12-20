# Galaxy 代码能力复核

## 结果

固定 10 道较难的算法题，每题只采一次输出。解法需要通过该题的所有小样例，再独立确认复杂度和题目约束才有机会计入目标。三个权重都在小样例阶段失败。用户要求的高难题独立完成率至少 90%，这批题至少要独立完成 9 道。

| Adhara2 适配器 | 可训练参数 | 实际有梯度 | 含 solve 且可解析 | 通过整题小样例 | 旧练习改写 | 新练习改写 |
|---|---:|---:|---:|---:|---:|---:|
| python40 | 23,824,000 | 21,366,400 | 5/10 | 0/10 | 1/8 | 0/8 |
| python48 | 28,588,800 | 25,639,680 | 7/10 | 0/10 | 0/8 | 1/8 |
| python56 | 33,353,600 | 29,912,960 | 7/10 | 0/10 | 1/8 | 3/8 |

[训练记录](natlife/results/train_python56.json) · [原始答卷](natlife/results/code_python56.json) · [反例](natlife/results/judged_code_python56.json) · [改写题](natlife/results/retention_python56.json) · [DirectML](natlife/results/gpu_python56.json)

两次扩秩都保留已有权重对应的增量。在 220 个模块上训练，分别用了 84 和 150 条样本，含 36 道新增练习的多种表述和旧任务回放。训练损失下降，仍会把最短子数组误解为整除计数，把有限交易误解为有冷却时间的交易。网页保留原版本。6 条 GPU 探针与 CPU 的 token 一致，语义可能同时出错。

每份答卷共准备 681 个固定与随机小例。语法失败或超时可能没有执行所有例子。练习改写每题 32 例，与训练任务有语义重合。题目和失败已用于分析，后续达标需要再留一组未参与调试的高难题。下一步优先把返回类型、条件、状态变化与反例加入学习信号，按题型分离训练和最终验收。

## 复现

在仓库根目录，使用已有的 Adhara2 权重和 python40。运行器通过 Playwright 将本地 Pyodide 资源提供给一次性 Chromium Worker，限制运行时间，外侧比较结果。评测程序不把模型代码传给本机 Python 执行。

```powershell
npm.cmd install --prefix .tools/wasmjudge --ignore-scripts --no-fund --no-audit pyodide@0.27.7
python -m playwright install chromium
python -m natlife.algorithm_practice
python -m natlife.continual natlife/data/algorithm.jsonl natlife/adapters/python48.pt --parent natlife/adapters/python40.pt --rank 48 --epochs 4 --lr 0.000055 --threads 6
python -m natlife.algorithm_contrasts
python -m natlife.continual natlife/data/algorithm_contrasts.jsonl natlife/adapters/python56.pt --parent natlife/adapters/python48.pt --rank 56 --epochs 4 --lr 0.000045 --threads 6
foreach ($name in 'python40','python48','python56') {
    python -m natlife.code_challenge natlife/adapters/$name.pt
    python -m natlife.wasm_judge natlife/results/code_$name.json
    python -m natlife.code_retention natlife/adapters/$name.pt
}
```
