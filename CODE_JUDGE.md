# Galaxy 代码能力复核

## 自研稀疏模型的两组新实验

[训练代码](natlife/program_train.py)与[执行判题](natlife/program_eval.py)分离。新增 40 道手写练习共 240 个表述，合并旧训练文件并去重，保留 106 种完整程序。440 条训练，每种程序留一个问法单独验证。没有将原题或第二组盲题的题干、答案、样例或反馈交给解码器。原题已用于分析，第二组由另一位代理独立构建，训练完成后首次执行。复跑这些题只能当回归用。

N1 的两层稀疏编码器从汉字和字节中学习条件向量，双层 LSTM 逐词元输出代码。共 2,835,675 个参数，其中 2,813,275 个参与训练。两组各 3,600 步，起始种子相同。第二组增设训练期题型识别损失，随机遮住部分已给出的代码前缀，并降低学习率。推理只保留生成所需参数。多处设置一起改动，比较结果不能单独归因于某一个改动。

| 结果 | 原始训练 | 加题意监督 |
|---|---:|---:|
| 训练抽样逐字复现 | 45/110 | 110/110 |
| 留出问法逐字复现 | 17/106 | 86/106 |
| 原 10 题语法及入口正确 | 10 | 9 |
| 另 10 题语法及入口正确 | 10 | 9 |
| 原题通过的单个样例 | 33/681 | 89/681 |
| 第二组通过的单个样例 | 1/692 | 1/692 |
| 两组整题通过 | 0/20 | 0/20 |
| 与训练程序逐字相同的答卷 | 20/20 | 15/20 |
| RX 5500 XT 对齐探针 | 6/6 | 6/6 |

[基础组训练](natlife/results/train_n1_program.json) · [判题和反例](natlife/results/program_n1_program.json) · [GPU](natlife/results/gpu_n1_program.json) · [题意监督训练](natlife/results/train_n1_grounded.json) · [判题和反例](natlife/results/program_n1_grounded.json) · [GPU](natlife/results/gpu_n1_grounded.json)

每题只生成一次。语法失败和超时可能导致部分样例未执行，分母是准备的样例数。原始组在第二组盲题中出现一次超时。没有题目进入复杂度复核。逐字复现的大幅提升仍未转化成高难编程能力。上线聊天模型没有使用这个实验分支。下一步需要在同一个程序内部变化数据结构、比较边界、目标、参数和返回类型，考查未见组合。

沿用本页下方离线判题环境。训练每 300 步保存一次优化器、随机状态、批次顺序和模型，恢复时追加 `--resume`。GPU 采用相同的 LSTM 权重逐层展开，对比整段输出和相同前缀的数值误差。

```powershell
python -m natlife.program_train
python -m natlife.program_train --grounded
python -m natlife.program_eval n1_program
python -m natlife.program_eval n1_grounded
$env:PYTHONPATH="$PWD/.tools/torch241"
python -m natlife.program_gpu n1_program
python -m natlife.program_gpu n1_grounded
```

## 此前的 Adhara2 结果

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
