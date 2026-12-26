# 程序规划与草稿修订实验

本分支独立运行，未接入聊天服务。固定高难回归的目标是独立通过至少 18/20 题。[首次隔离判定](natlife/results/program_reason_a_challenge.json)中，三个分支均为 **0/20**。各有一道程序通过全部样例，但未通过训练重合筛查。已用封存的输出及独立执行记录复核全部三套评测。

| 固定高难回归 | 独立完成 | 通过的样例 | 运行错误 | 错答 | 未生成 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 关闭规划 | 0/20 | 93/1,373 | 16 | 3 | 0 |
| 启用规划，直接交草稿 | 0/20 | 111/1,373 | 11 | 6 | 2 |
| 启用规划，修订后提交 | 0/20 | 98/1,373 | 13 | 5 | 1 |

与关闭规划相比，启用规划改变了 18 个程序。修订改动了 9 份草稿，独立完成数没有增加，通过的样例减少 13 个。此题组已多次使用，结果仅代表固定回归。有限样例无法验证复杂度或算法原创性。

## 同一程序，多种语言表述

[第二轮训练](natlife/results/program_reason_syn1_training.json)沿用原有程序与动作，增加了 16,799 种表述，共 43,858 个输入，经过语法排除后为 43,739 个。仍然只有 4,100 个规范程序、556,126 个动作位置，2,340,730 个模型参数中 1,982,366 个与梯度相连。新课程让同一程序的不同表述在潜在表示中接近。训练时隐藏部分多字特征，生成时只提供一个问题。

[组合回归](natlife/results/program_reason_syn1_composition.json)与首轮使用相同题目。修订分支在常见表述上仍为 200/200，改写后从 0/200 增至 36/200，样例通过 2,181/8,000。改写后有 75 题运行报错，87 题答错，1 题超时，1 题没有生成。在 123 组样例向量互异的子集上，22 组两种表述都通过且程序未匹配训练结构。关闭规划和只交草稿在 200 个改写上的通过数分别是 25 和 32。

[开发集](natlife/results/program_reason_syn1_development.json)留出顺序组合的修订结果是原表述和改写各 170/179。整族留出部分为两个算法族共 24 题，仍为 0/24。[固定高难组](natlife/results/program_reason_syn1_challenge.json)三个分支各有一道全部样例通过但结构与训练重合，独立完成均为 **0/20**。关闭规划、交草稿、修订的样例通过数为 71、124、74，分母均为 1,373。修订分支有 13 道运行错误，其中 9 道是类型错误。修订带来的提升仅限部分测试，未接入网页。

三个套件全部先封存再在隔离环境执行，复跑生成与判题记录均一致。复现需要已核验的第一轮模型和隔离执行依赖。另取空标签，第二条命令默认完成封存、判题与复核。

~~~powershell
python -B -m natlife.program_rephrase_fit repeat2
python -B -m natlife.program_rephrase_run repeat2
python -B -m pytest -q -p no:cacheprovider tests/test_program_rephrase.py
~~~

## 首轮未见组合和说法

[200 组独立对照](natlife/results/program_reason_a_composition.json)使用相同的输入输出要求，每题两种表述，判定时各执行 40 组样例。修订分支能完成 200/200 道课程常见措辞的题目，同题换成新表述后为 **0/200**，只有 102/8,000 个样例通过，其中 147 题运行报错、42 题答错、11 题没有生成。草稿在两种表述上也是 200/200 和 0/200，关闭规划得到 161/200 和 0/200。常见题面的高分没有迁移到新措辞。

[开发集复核](natlife/results/program_reason_a_development.json)中，修订分支在留出顺序组合上完成原表述 167/179、改写 166/179。整个算法族留出的 24 题独立完成 0 题。开发集的两种表述与前述 200 组来源不同，应分开报告。

下一步需分别验证从多种表述中抽取相同操作、学习新的算法组合、发现和修复程序错误。原题和改写均已用于诊断，下一轮保留它们作回归，另建未见表述与跨算法留出集。

## 方法与边界

[全量训练](natlife/results/program_reason_a_training.json)从 program_shape_a 迁移，共 2,340,730 个参数，其中 1,982,366 个与梯度连通。单线程 CPU 训练 20 轮，每轮覆盖 4,100 个不同程序。峰值提交内存为 823.5 MiB。训练材料有 30 个程序未通过语法检查，新增的四步组合课程无此类跳过。

模型从题面预测潜在操作，训练时使用语法树依赖、题面与程序对齐、相近错误程序辨别等辅助信号。修订分支先写一个草稿，再读自己的草稿并从头写一次。各分支使用同一份权重，关闭规划是推理期消融。每个分支每题只提交一个答案，分支间不选优。封存后才构造测试向量，生成程序仅在离线 Pyodide 0.27.7 Worker 内执行。复核会重新生成答案并比对已存判定记录。

[小规模试验](natlife/results/program_reason_p1_pilot.json)在 26 个留出的完整四步组合上，草稿和修订均通过 26/26，关闭规划通过 11/26。修订没有改动输出。这些操作分别都在训练中出现过，不能算作高难算法创新。

全量组合课程有 14 种取值序列、5 种条件、4 种变换和 5 种汇总，共 1,400 个组合。按固定规则留出 200 个完整组合，每题测试课程常见表述及新表述，二者使用相同的 40 组输入。报告另列与同域训练组合在有限输入上行为不同、且两种表述都通过训练重合筛查的数量。行为筛查只覆盖该课程的有限样例。

## 本地复现

需要父模型、本机历史训练材料、CPU 版 PyTorch、Playwright Chromium 和离线 Pyodide。权重、原始答案与判定分片保留在本机的 natlife/adapters。已有记录禁止覆盖。以下命令使用新标签重新训练和评测。若已有 a 标签的全部报告，可把标签改为 a，跳过训练和封存，单独执行 audit。

~~~powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$tag = 'repeat1'
python -B -m natlife.program_reason_fit $tag --epochs 20 --batch 12
foreach ($step in @('seal','judge','audit')) {
    foreach ($suite in @('challenge','development')) {
        python -B -m natlife.program_reason_run $step $tag --suite $suite
        if ($LASTEXITCODE) { throw "$step $suite failed" }
    }
    python -B -m natlife.program_reason_composition $step $tag
    if ($LASTEXITCODE) { throw "$step composition failed" }
}
python -B -m pytest -q -p no:cacheprovider tests/test_program_reason.py tests/test_program_reason_composition.py
~~~

小规模试验使用独立标签，训练选项为 --pilot --epochs 45 --batch 14，评测模块为 natlife.program_reason_run，套件为 pilot。
