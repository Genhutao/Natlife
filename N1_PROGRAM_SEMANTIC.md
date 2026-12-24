# N1 路径约束的组合迁移

**离线开发实验，历史高难独立通过仍为 0/20。** 本轮只研究共享 Dijkstra 搜索框架的路径问题，未访问旧高难试题和答案，未改动服务。六个分支的 325 份不同提交已全部判定，[完整报告](natlife/results/program_semantic_execution.json)经重新生成提交、逐批核对通过。下表为主分支 local 的结果。

| 开发组 | 整题通过 | 输入通过 | 可静态解析并通过变量检查 | 命中训练重合 |
|---|---:|---:|---:|---:|
| [独立作者新表述](natlife/program_semantic_blind.py) | 2/8 | 640/792 | 8/8 | 0 |
| [单项教学子句重新组合](natlife/program_semantic_eval.py) | 63/64 | 6311/6336 | 64/64 | 0 |

另一位编写者只按指定操作和接口撰写 8 道中文题。四对各改一个因素，主模型没有同时通过任何一对。8 个操作组合也在 64 题中出现，两行不能相加。64 个组合开发时曾直接给出语义字段做静态解析检查。这项实验没有测量跨算法的盲测能力。整句读取器在改写组为 2/8，在重组组为 42/64。移除计数、移除状态或取消分叉约束的三个对照在两组均未通过整题。旧版 Binder D 在改写组为 0/8。主模型对改写题的五个字段分别识别正确 4、8、7、5、8 次，其中方向和状态条件的误判最突出。

[课程](natlife/program_semantic_course.py)的 36 个程序只带折扣计数器或单个有限状态约束，允许两个都没有，明确拒绝生成两者并用的程序。测试要求同时维护折扣次数和步数奇偶、连续边权限制或零价边出现情况。程序骨架和操作知识来自人工教学，迁移集中在两种状态的组合。

[训练](natlife/program_semantic_fit.py)用 15,720 个词元位置拟合可变长度后缀模型。在同一后缀下，只有固定其余字段时观察到该字段的所有相关取值，才允许它控制下一个词元。去掉该要求的模型能复现 36 份教学程序，但直接输入组合字段时 64 份均无法结束。加上约束后 64 份都能解析。主模型推理只从题面预测五个字段，逐词元贪心生成，最多 768 步。没有按题检索、调用教学渲染器或运行后修补。主分支使用[局部读取器](natlife/program_semantic_local.py)的 42,658 个参数及 44,239 个词元参数。两份训练记录见[程序及整句读取器](natlife/results/program_semantic_training_v2.json)和[局部读取器](natlife/results/program_semantic_training_local.json)。

[判题](natlife/program_semantic_run.py)先封存，各分支每题一份提交。初始 98 个输入未能区分一组恰好与至多的要求。执行任何候选前保留所有输入，统一加上单向零价边且 k=2 的第 99 例，两次封存逐条核对答案相同。小例用逐轮松弛独立计算，另有 400、401 步链。各题共享输入，同题相同源码才共用判定。由原有离线 Pyodide 0.27.7 Worker 执行。通过有限输入不能证明复杂度达标。对照包括原整句读取器、取消语义分叉约束、移除计数器、移除状态约束及仅在 8 题上复测 Binder D。训练来源筛查仅适用于本轮分支。

## 复现与续判

需现有离线判题环境和 Binder D 本机权重。全新实验在无同名存档的副本中依次执行下列命令。已封存且进程中断时，从 judge 继续。完整报告已有时只执行 audit，复算提交并核对逐批记录，不再次运行候选。

~~~powershell
python -B -m natlife.program_semantic_fit
python -B -m natlife.program_semantic_local
python -B -m natlife.program_semantic_run seal
python -B -m natlife.program_semantic_run judge
python -B -m natlife.program_semantic_run audit
python -B -m pytest -q -p no:cacheprovider tests/test_program_semantic.py
~~~

10 项测试已通过。本机权重、题面与逐题记录仅保留在 natlife/adapters/program_semantic*。本轮没有 GPU 验证或线上接入。

