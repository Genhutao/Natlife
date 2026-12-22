# Galaxy 代码能力复核

[从线索识别到程序执行](N1_ORDER_PROGRAM.md)记录了 150 题对照。固定高难组中编译器辅助通过小样例 2/20。两题都能由已见操作组合生成，独立完成仍为 0/20。

## 独立生成与重组的复核

[六个版本的汇总](natlife/results/induction_evidence.json)按完整程序和标准化语法树检查训练重合。历史高难测试包含 20 道题，逐题单次生成。得分最高的两个版本各有一道通过全部小样例，但都能匹配到训练实现。分母仍为 20，六版的独立通过上限均为零。各轮共享测试，禁止把不同轮次的命中合并。诊断中复用了历史题面的项目和新留出的项目也需分开报告。

[代码片段重组](N1_COMPOSITIONAL.md)再将接口连接方式和语句步骤作为学习目标。新的组合测试能区分熟悉片段重组和独立解题。固定高难组依旧没有通过的独立程序，距离 90% 的目标至少差 18 题。封存与执行明细在本机，公开的汇总列出了哈希与重合统计。

## 梯度核查与勘误

旧 `n1_variety` 的双向层虽然存在于存档中，`PhaseProgram.read_parts` 当时通过 `super().planning` 直接走父类，生成和训练均绕过子类定义的关系层。旧版的程序词元存在性预测头也没有参与损失。此前将 PyTorch 的 `requires_grad` 元素数描述为实际更新数，现更正如下。历史成绩归于当时生效的网络，不能据此推断双向层提升了改写能力。

[复核脚本](natlife/program_connectivity.py)用固定六道训练题执行一次反向传播。“梯度连通”统计梯度张量存在的参数元素，“单批非零”数出该批实际非零的元素。稀疏词表和专家在单个批次中只使用部分参数。最后一列在同一训练批上关闭双向路径，比较 1,269 个目标位置的最高分词元。单批结果不代表完整训练期间累计更新的参数个数。

| 版本 | 声明可训练 | 梯度连通 | 单批非零 | 关闭关系层后变化 |
|---|---:|---:|---:|---:|
| [分段版](natlife/results/connectivity_n1_phases.json) | 4,695,177 | 4,561,814 | 2,754,451 | 无关系层 |
| [旧扩展版](natlife/results/connectivity_n1_variety.json) | 6,108,730 | 4,693,274 | 2,876,215 | 0 |

新版本单独保存，旧存档沿用原先的实际前向路径。训练前同时排除上次来源复核命中的 `interval_profit` 和 `technique_mirror_tail` 两个程序族。从 `n1_breadth` 重新开始，校验每个可训练参数是否连接到损失。保留旧题组和原有判题、重合复核规则。比较版本时需要考虑剔除的程序和训练步数差异。

## 程序分段、题面改写和训练重合核查

2026-12-21，在同一台机器上对原题组和保留组分别生成一次。每道题在独立的离线 WebAssembly 环境判题。模型生成时只收到题面，不运行样例，不检索训练程序，不用参考解修补输出。

| 实验 | 旧组合 144 题 | 新组合 48 题 | 熟悉程序的新问法 64 题 | 高难小样例 20 题 | 排除重合的高难通过数 |
|---|---:|---:|---:|---:|---:|
| [相邻对照](natlife/results/origin_n1_delta.json) | 143 | 37 | 0 | 0 | 0 |
| [分段注意力](natlife/results/origin_n1_phases.json) | 140 | 41 | 3 | 1 | 0 |
| [旧扩展版](natlife/results/origin_n1_variety.json) | 140 | 38 | 11 | 1 | 0 |

分段版在训练时从不同程序共享的后缀学习步骤边界。推理时由网络分配注意力。旧扩展版从更早的 n1_breadth 开始，排除了先前重复的整个 interval_profit 族，训练时加入同义题面对比损失。保留 1,485 个程序和 5,857 条题面，参数总数为 6,131,130。实际梯度连通情况见上表。两版在 RX 5500 XT 上都与 CPU 生成了相同的六组测试词元。见[旧扩展版训练](natlife/results/train_n1_variety.json)、[改写](natlife/results/n1_variety_technique.json)、[组合](natlife/results/n1_variety_pairs.json)和 [GPU](natlife/results/gpu_n1_variety.json)。

四组新增参考程序的离线样例全部通过。[32 个基础算法](natlife/results/technique_corpus.json)共 244 例，[108 个区间算法](natlife/results/range_corpus.json)共 1,896 例，[104 个网络算法](natlife/results/network_corpus.json)共 1,651 例，[96 个文本算法](natlife/results/language_corpus.json)共 1,536 例。样例通过只用于判断能否作为训练材料。

[来源复核](natlife/program_provenance.py)在生成完成后核验题面和提交散列，检查原文相等以及仅改变局部变量名、排版、注释的情况。分段版通过的保留题第 4 题与 interval_profit 完全相同，旧扩展版通过的第 8 题与 technique_mirror_tail 完全相同。两题均剔除。这个检查仍会漏掉语义等价的不同实现。小样例和未命中重合检查都无法单独证明独立完成，更没有达到 90% 目标。旧扩展版的高难题中有 11 个程序未能解析。

运行命令需要准备本地权重和判题依赖。评测单独在训练结束后执行。

```powershell
python -m natlife.algorithm_verify --technique
foreach ($series in 'network','range','language') { python -m natlife.algorithm_verify --series $series }
python -m natlife.phase_train
python -m natlife.phase_train --variety --steps 24600 --threads 3
foreach ($name in 'n1_phases','n1_variety') {
    python -m natlife.program_eval $name
    python -m natlife.pair_eval $name
    python -m natlife.composition_eval $name
    python -m natlife.technique_eval $name
}
```

在准备好的 DirectML 环境中运行 `python -m natlife.program_gpu n1_variety`。后续迁移应以新隐藏算法和多规模输入复核。不得将复现训练实现的题算作独立解题。

## 相近题目的关键分歧

新建 [192 个程序的组合课程](natlife/results/paired_corpus.json)，每个程序有 3 种提问、12 组输入。训练 144 个程序，留出 48 个程序，共 2,304 个参考用例在离线 WebAssembly 中核对。每题生成前就固定抽取一种问法进行一次判题，其余问法只测源码复现。训练时给每对程序相同的前缀扰动，在正确序列第一次不同的地方增加区分损失。部署时只提供一个题面。

三组均从同一规划模型扩到 3,592,882 个参数，其中可训练 3,570,482 个。训练随机种子、词表、步数 5,200 和每批 10 条相同。两组新增课程的抽样过程也相同。训练数据有 4,085 条旧表述，新增组再加入 432 条。仅复习组也沿用扩展后的词表。

| 训练 | 新组合整题小例 | 旧组合整题小例 | 原始与留出高难整题 | RX 5500 XT 同序列 |
|---|---:|---:|---:|---:|
| [仅复习](natlife/results/train_n1_replay.json) | [0/48](natlife/results/n1_replay_pairs.json) | [143/144](natlife/results/n1_replay_combinations.json) | [0/20](natlife/results/program_n1_replay.json) | [6/6](natlife/results/gpu_n1_replay.json) |
| [增广](natlife/results/train_n1_pairs.json) | [21/48](natlife/results/n1_pairs_pairs.json) | [142/144](natlife/results/n1_pairs_combinations.json) | [0/20](natlife/results/program_n1_pairs.json) | [6/6](natlife/results/gpu_n1_pairs.json) |
| [增广加区分损失](natlife/results/train_n1_delta.json) | [37/48](natlife/results/n1_delta_pairs.json) | [143/144](natlife/results/n1_delta_combinations.json) | [0/20](natlife/results/program_n1_delta.json) | [6/6](natlife/results/gpu_n1_delta.json) |

[原规划模型](natlife/results/n1_planning_pairs.json) 新组合 0/48。改进集中在训练过的操作之间重新组合。以上是固定种子的实验，旧组合已反复用于开发。小例通过率没有经过复杂度复核，不能当作高难题独立完成率。三组都没有达到 90% 的高难题目标。

```powershell
python -m natlife.paired_verify
foreach ($n in 'n1_replay','n1_pairs','n1_delta') {
    python -m natlife.pair_train $n --threads 2
    python -m natlife.pair_eval $n
    python -m natlife.composition_eval $n
    python -m natlife.program_eval $n
}
$env:PYTHONPATH="$PWD/.tools/torch241"
foreach ($n in 'n1_replay','n1_pairs','n1_delta') { python -m natlife.program_gpu $n }
```

## 程序规划与独立选稿

参数扩到 3,588,547，其中可训练 3,566,147。新加入的 [31 个程序](natlife/results/contest_corpus.json) 有 93 种问法和 206 个小例，全部在隔离环境中核对。剔除存在题意重合风险的九个候选练习后才训练。共 1,025 个程序、4,085 个训练表述。教师程序的参数个数、名称和语法树节点用于联合训练，生成时由 N1 自己从题面预测。[同类组合](natlife/results/n1_planning_combinations.json) 实测 138/144，上一版 139/144。

独立的 103,885 参数评估网络学习识别课程程序的删除、重复和替换。保留的 100 个程序只对评估网络留出，编写网络已经见过。2,048 个真伪样本判断正确 1,892。每题生成 12 条候选路径，由模型按概率、完整度及参数个数一致性选一条。只执行选中的程序，模型看不到测试输入、输出和执行反馈。

| 相同 20 题 | 语法失败 | 运行失败 | 答案错误 | 通过小例 /1,373 | 通过整题 |
|---|---:|---:|---:|---:|---:|
| [直接生成](natlife/results/program_n1_planning.json) | 12 | 6 | 2 | 64 | 0 |
| [神经网络选稿](natlife/results/program_n1_review.json) | 5 | 10 | 5 | 123 | 0 |

目标至少为 18 道整题。两版均未达标。运行时未验证渐近复杂度。[生成网络](natlife/results/gpu_n1_planning.json) 6 个对照样例和[评估网络](natlife/results/gpu_n1_review.json) 32 个原程序及 32 个损坏版本在 RX 5500 XT 上与 CPU 的决策相同。设备测试未覆盖完整的候选搜索。

从 n1_algorithms 接续，最后两条用项目 DirectML 环境执行。

```powershell
python -m natlife.algorithm_verify --contest
python -m natlife.program_train --planning --steps 10200
python -m natlife.program_eval n1_planning
python -m natlife.composition_eval n1_planning
python -m natlife.program_review_train
python -m natlife.program_eval n1_planning --review
python -m natlife.program_gpu n1_planning
python -m natlife.review_gpu
```

## 追加十三类课程后的复测

新增加的[训练程序](natlife/algorithm_lessons.py)共 312 份，每份有三种中文和一种英文问法。它们只用于训练。[离线验证](natlife/results/algorithm_corpus.json)运行了 3,216 个小例，逐个核对类型和内容。训练开始时再次校对输入摘要。复测用的 144 个组合仍来自前十六类，题面选择、样例与提交次数保持不变。

| 指标 | 十六类 | 追加后 |
|---|---:|---:|
| 训练表述 / 不同程序 | 2,744 / 682 | 3,992 / 994 |
| 总参数 / 可训练参数 | 3,103,182 / 3,080,782 | 3,134,512 / 3,112,112 |
| 旧练习留出问法逐字一致 | 97/106 | 101/106 |
| 组合程序四种表述逐字一致 | 558/576 | 562/576 |
| 组合整题小样例全部通过 | 139/144 | 139/144 |
| 组合逐个小样例 | 3,945/4,048 | 3,928/4,048 |
| 独立高难题整题通过 | 0/20 | 0/20 |
| 独立题逐个小样例 | 42/1,373 | 0/1,373 |
| RX 5500 XT 与 CPU 输出一致 | 6/6 | 6/6 |

新权重在组合题中仍错了 1 道网格扩散和 4 道离线统计。独立高难的 20 份输出中有 11 份语法错误，另 9 份运行时出错。5 份代码逐字复现了训练程序。样例数分母按准备的总数计算，遇到语法或运行错误不代表已经执行每一例。增加同类练习未改善高难泛化，保留旧权重作对照。本轮未替换聊天模型。

[训练](natlife/results/train_n1_algorithms.json) · [组合](natlife/results/n1_algorithms_combinations.json) · [独立](natlife/results/program_n1_algorithms.json) · [GPU](natlife/results/gpu_n1_algorithms.json)

准备本文下方的 n1_breadth 和判题环境后执行。

```powershell
python -m natlife.algorithm_verify
python -m natlife.program_train --algorithms --steps 15600
python -m natlife.program_eval n1_algorithms
python -m natlife.composition_eval n1_algorithms
$env:PYTHONPATH="$PWD/.tools/torch241"
python -m natlife.program_gpu n1_algorithms
```

## 组合训练与独立任务

N1 在两组独立高难算法题上仍为 **0/20**。这两组题已经看过结果，继续复测属于回归。另一个实验固定题型，留出条件、目标或运算的整组组合，检查在同一类程序里能否组合出没有见过的解法。不能用这个实验的通过率代替目标中的独立高难完成率。

[解码器](natlife/compositional_code.py)在输出每个 Python 词元时，用四头注意力回读题目隐藏状态。训练时同时预测程序使用的词元集合和题型。训练器从早期题意监督权重继续扩展词表，不输入测试题解、执行反馈或测试用例。课程包括[窗口](natlife/window_curriculum.py)、[序列](natlife/sequence_curriculum.py)、[图和树](natlife/graph_lessons.py)以及[字符串和区间](natlife/structured_lessons.py)。训练程序与留出程序没有整份重合，但同一生成器的源代码有大量公共部分。

| 指标 | 七类组合 | 十六类组合 |
|---|---:|---:|
| 训练表述 / 不同程序 | 1,592 / 394 | 2,744 / 682 |
| 参数 / 可训练参数 | 3,086,794 / 3,064,394 | 3,103,182 / 3,080,782 |
| 保留的旧练习问法逐字一致 | 97/106 | 97/106 |
| 新组合四种表述逐字一致 | 256/288 | 558/576 |
| 新组合预选一次提问通过全部小样例 | 64/72 | 139/144 |
| 新组合逐个小样例 | 1,864/1,984 | 3,945/4,048 |
| 两组独立高难题有可解析的 solve | 16/20 | 9/20 |
| 两组独立高难题逐个小样例 | 62/1,373 | 42/1,373 |
| 两组独立高难题整题通过 | 0/20 | 0/20 |
| RX 5500 XT 和 CPU 逐词元一致 | 6/6 | 6/6 |

同类组合的表述由固定种子提前选定，每题只提交一次，在隔离的 Pyodide 工作者中运行。另三种只核对字符串。训练和测试没有共享完整程序，十六类中 139 份通过小样例的输出也均未逐字复现训练程序。失败的 5 题包含网格扩散、字符串匹配和离线统计，2 份误用了完整旧解。尚未验证时间复杂度。独立题中可见参数表与数据结构来自不同题型的错误，说明仍缺乏陌生问题上的可靠规划和代码生成能力。

[七类训练](natlife/results/train_n1_composition.json) · [组合判题](natlife/results/n1_composition_combinations.json) · [独立题](natlife/results/program_n1_composition.json) · [GPU](natlife/results/gpu_n1_composition.json)

[十六类训练](natlife/results/train_n1_breadth.json) · [组合判题](natlife/results/n1_breadth_combinations.json) · [独立题](natlife/results/program_n1_breadth.json) · [GPU](natlife/results/gpu_n1_breadth.json)

准备下方的 n1_grounded 父权重和本机判题环境。训练追加 `--resume` 可从同参数配置的断点恢复。训练数据摘要和词表长度不一致会停止恢复。组合判题按题写入临时文件，复跑时核对权重、种子和已生成的程序。

```powershell
python -m natlife.program_train --compose --steps 6500
python -m natlife.program_train --breadth --steps 9800
python -m natlife.program_eval n1_composition
python -m natlife.program_eval n1_breadth
python -m natlife.composition_eval n1_composition
python -m natlife.composition_eval n1_breadth
$env:PYTHONPATH="$PWD/.tools/torch241"
python -m natlife.program_gpu n1_composition
python -m natlife.program_gpu n1_breadth
```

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
