# 可执行代码的蒸馏与内化路径

2026-12-28。现有高难固定题组仍为 `independent_pass_upper_bound=0`。本轮没有继续放大单一课程的拟合分数，而是把编程训练数据改成可执行验收的分离生成流程。

## 为什么拆成四个独立请求

单次请求同时生成题面、实现和自测时，教师写错的期望答案会把正确实现判错，写错的实现也常被自己的测试放过。小样本审计中，两次旧流程均为 `0/2` 通过。分离流程的 6 道试用样本在当时更严格的首版门控下通过 2 道，随后生产样本改用下文记录的稳定阈值。

现在每道题依次经过：

1. `program2_problem` 只生成中文题面和精确函数签名，不生成实现或测试。
2. `program2_solution0` 与 `program2_solution1` 只看到题面，各自生成不同实现，彼此及测试均不可见。
3. `program2_audit0` 与 `program2_audit1` 只看到题面，从不同角度各自生成 12 项测试，参考实现不可见。
4. 离线 Pyodide 在隔离 Web Worker 中执行，不使用宿主机 Python。

## 接收门控

训练样本必须同时满足：

- 两份实现源码不同，均通过 AST 导入和顶层副作用检查。
- 两份实现必须在两套测试的全部输入上执行成功，且每个输入输出完全相同。
- 每套独立测试至少 10/12 确认两份实现的共同结果。
- 两套合计至少 21/24 确认；约八分之一以内的独立测试噪声可容忍，更低的题拒绝。
- 题面与测试不得进入训练文本，只保留题面和获胜实现。

这会拒绝实现分歧、公共实现错误、题面歧义和弱测试。它仍是模型共识与执行证据，不是形式化证明，因此还不能替代固定高难题组。

## 小样本证据

`code3pilot` 的 6 道分离样本中：

- 6 道题面全部通过结构检查。
- 6 道题面、12 份独立实现和 12 套独立测试共 30 个任务，经重试后全部通过各自格式检查。
- 两套独立测试共 144 个观察项，两份实现一致 121 项。
- 首版门控接受 2/6。当时要求至少一套 12/12，其中另一套分别为 11/12 和 8/12；当前稳定门控还会要求每套至少 10/12，因此首版 8/12 的样本不会进入最终导出。
- 4 道被拒绝，均因两份实现在至少一套测试上出现行为分歧，故不能确定哪份是真正确。

本次运行计入全局教师账本，包含失败与重试，不把格式重试排除在成本外。

`code3batch1` 进一步覆盖序号 100–159 的 60 道生产样本。60 道题面全部通过格式校验，53 道拿齐两份实现和两套测试。按“每套至少 10/12、合计至少 21/24”的门控，最终接受 12 道，拒绝 48 道，样本合格率为 20%。拒绝原因包括两份实现行为分歧、测试弱确认和缺失独立结果。隔离验收执行了 106 组候选提交，没有运行固定高难题组，也没有把开发测试放进训练文本。

`code3batch2` 覆盖序号 200–259，最终拿齐 60 道题面、120 份实现、114 套独立测试和 57 道完整组合，接受 14 道，拒绝 46 道。

`code3batch3` 使用新种子 824713 覆盖序号 300–359，拿齐 60 道题面、117 份实现、117 套测试和 55 道完整组合，仅接受 5 道，拒绝 55 道。三批通过率分别为 12/60、14/60、5/60，说明同一模型在更换随机生成种子后质量波动很大，不能把扩大请求数当成线性增长的数据量。

三批合并后得到 31 道可信样本，按题面哈希切分训练 25、开发 6。固定目标文本重合筛查没有拒绝项；训练/开发集均未包含测试文本。

三批共 1,095 次账本请求，包含失败、重试和执行验收，累计 charged 约 177.9 万 token，仍远低于用户授权的 50 亿 token 上限。

25 条训练样本在当前 tokenizer 下长度范围为 639–3155，没有超过 3800 的安全过滤线。`studio304` 已在 `code4` 的 6 道开发题上完成独立基线，结果为 **0/6 完整通过、0/6 可解析**，耗时 525.64 秒，三题生成到上限后为语法错误、两题缺少 `solve`、一题在 432 token 处结束但语法无效。报告见 [code_eval_code4_base304.json](natlife/results/code_eval_code4_base304.json)。随后已启动 `studio400code`，从 `studio304` 提升到秩 400，25 道代码训练题重复 81 次共 2,025 个代码步，与 `wave107` 的 5,854 步广域回放混排，总计 7,879 步。训练尚未完成，不把训练步数或样本合格率当作程序能力提升。



## program110 分批生成与执行验证

2026-12-29 启动 `program110`，序号 1000–1199、种子 824714。该批继续把题面、两份实现和两套测试分到互不可见的请求中，使用 `.tools/` 中不提交的教师凭据，账本批上限 20,000,000 token。

第一批 100 题已经完成全部生成阶段和离线 Pyodide／WASM 验收：

- 题面阶段 110 次请求，100 个有效，10 个因双重格式、结构或签名拒绝。
- 实现阶段结束时累计 342 次请求、295 个有效；扣除有效题面后得到 195 个有效实现响应。另累计 24 个不完整与 23 个格式／导入／危险构造拒绝。
- 测试生成阶段结束时累计 576 次请求、486 个有效；扣除前两阶段后得到 191 个有效独立测试响应，另有 66 个格式／重复测试／值类型等拒绝及 24 个不完整响应。
- 离线执行验收对 100 道题执行了 172 个候选实现，共覆盖 2,067 个测试输入。最终 **接受 19 道、拒绝 81 道**。拒绝构成为：两份实现行为分歧 42、独立测试确认不足 25、缺少必要部件 11、两份实现重复 3。
- 接受题写入本机私有快照 `natlife/adapters/studio/code3program110_part1_verified.json`，其行哈希为 `2b57e7f3a3621f452cc57066d536c95e4aedca91eca2b98cdc5ab770632131b3`。公开脱敏统计见 [program110_part1_verification.json](natlife/results/program110_part1_verification.json)。

第二个序号段 1100–1199 仍在生成。完成后只验证该段，不重复覆盖 part1：

```powershell
python -B -m natlife.program_teacher verify --db natlife/adapters/studio/usage.sqlite3 --out natlife/adapters/studio/code3program110_part2_verified.json --start 1100 --count 100 --seed 824714
python -B -m natlife.code_archive natlife/adapters/studio/code3batch1_verified_threshold.json natlife/adapters/studio/code3batch2_verified_threshold.json natlife/adapters/studio/code3batch3_verified_threshold.json natlife/adapters/studio/code3program110_part1_verified.json natlife/adapters/studio/code3program110_part2_verified.json --tag code5
```

`code5` 的接受数、训练／开发划分、与固定保护题目的重叠屏、不能进入训练文本的测试材料及数据哈希都以 `code_archive` 报告为准。19/100 是教师生成数据经执行门控的接受率，不是 Galaxy 的编程成绩；仍必须重新跑固定高难题与公开开发题门控。

`code5a` 已先把历史三批共识题与 program110 part1 合并，50 道接受题全部通过去重与保护题目重叠屏，划分 40 道训练、10 道开发，拒绝 0；数据集哈希为 `50abc28f16ccffe297389ec1e2f38fd33af934e12f060c2b4359de5675d3f18a`，公开报告见 [code_training_code5a.json](natlife/results/code_training_code5a.json)。`public_code_course.archive_tags` 已允许显式选择新的已核验私有存档，[public_code_fit.py](natlife/public_code_fit.py) 与 [sleep_public_fit.py](natlife/sleep_public_fit.py) 均支持 `--code-archive code5a`。真实 tokenizer 调度预览为 40+129+310 共 479 道训练题、200 个代码批次重复 10 次共 2,000 代码步、0 个长样本跳过，加 5,854 步回放，总 7,854 步。它尚未启动训练，不能计作模型编程成绩；第二序号段完成后再决定是否由 `code5a` 升级为合并两段的 `code5`。

## GitHub 公开代码题库扩展

2026-12-29 增加了公开代码题库的固定版本导入路径。HumanEval 使用 MIT 许可，来源为 `openai/human-eval` 提交 `b9453e8f1865df0a0057a1383767caa400acfbcf`，数据 blob `998d25196e17af24daf9b6cb3a975fe752528e46`。数据文件 SHA256 为 `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef`，许可证全文保存在 [THIRD_PARTY_LICENSES/HumanEval-MIT.txt](THIRD_PARTY_LICENSES/HumanEval-MIT.txt)。

新增 [public_code.py](natlife/public_code.py) 把 164 道公开题严格改写为统一 `solve` 入口，并只允许安全导入、函数定义、常量赋值与禁用调用审计。最终接受 161 道，拒绝 3 道：`HumanEval/91` 和 `/162` 使用未允许导入，`/160` 使用被禁用的反射调用。逐题在独立命名空间用原题测试执行标准解，161 道全部通过后导出；该本地验证不生成额外训练文本。保留 129 道训练、32 道公开开发。

第二个公开来源为 Google Research `mbpp/sanitized-mbpp.json`，固定提交 `b58316bfe718ba898b4a6f332624186b17140061`，数据 blob `a999d25df7e489e4c183cadfa5c0ecf557a702b6`，SHA256 `ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9`，仓库许可证为 Apache-2.0，全文保存在 [THIRD_PARTY_LICENSES/google-research-APACHE-2.0.txt](THIRD_PARTY_LICENSES/google-research-APACHE-2.0.txt)。[mbpp_code.py](natlife/mbpp_code.py) 将题面、函数签名和标准实现转换为统一 `solve`，接受 388 道，311 道训练、77 道开发。拒绝 39 道，主要是未允许的标准库导入及一道不安全属性访问。接受题的 388 份标准解全部通过原测试。MBPP 71 与 141 具有相同提示和等价排序语义，课程按提示只保留前者并记录后者为重复。

[public_code_course.py](natlife/public_code_course.py) 将私有共识 `code4`、HumanEval 与 sanitized MBPP 合并。去重后共 579 个唯一提示，其中 464 道训练题、115 道开发题。真实 Adhara tokenizer 调度预览得到 464 道可训练题、186 个代码批次，重复 11 次共 2,046 个代码步，长样本跳过数为 0；配合 `wave107` 的 5,854 回放步，总课程为 7,900 步。相比 `code4` 的 25 题重复 81 次，更新仍约占三成，但题目和批次多样性显著增加。[public_code_fit.py](natlife/public_code_fit.py) 是从 studio 父模型启动扩展代码专用的入口。当前运行中的 `studio400code` 尚未结束，因此这些公开语料只完成导出与单元验证，尚未启动新训练，也不把公开题数当作能力提升。

## 公开开发集独立评测

[public_code_eval.py](natlife/public_code_eval.py) 从导出行加载 `dev` 分片，只把生成的 `solve` 代码与未进入模型输入的原题测试送入隔离 Pyodide Worker。HumanEval 的 `check(solve)` 与 MBPP 的断言会在 Worker 内执行，失败按语法、断言或运行时错误分类。沙盒对照已通过。

在 `--limit 64 --max-tasks 1` 烟测下，`studio304` 对 HumanEval/157 生成语法错误，报告 0/1，耗时 19.3 秒，结果见 [public_code_eval_public_smoke304.json](natlife/results/public_code_eval_public_smoke304.json)。MBPP/630 的同类烟测同样为语法错误、0/1，耗时 17.1 秒，报告见 [public_code_eval_public_smoke304_mbpp.json](natlife/results/public_code_eval_public_smoke304_mbpp.json)。两条结果只验证判题链路，不是完整开发集基线。另一个固定分层样本（HumanEval/157、/45 与 MBPP/630、/429，各128 token）四题均为语法错误，0/4，耗时94.3秒，报告见 [public_code_eval_public_base304_strat4_128.json](natlife/results/public_code_eval_public_base304_strat4_128.json)。部分评测现按数据源轮询取样，避免 `max_tasks` 只截到第一个来源。完整 109 道公开开发题评测尚未运行，不能从烟测推断通过率。

## 训练出口

[代码快照导出](natlife/code_archive.py) 要求至少 20 道共识样本，按题面哈希划分训练/开发集，并筛查固定目标题目的文本重合。它输出 Message/Target JSONL，不包含测试。

[代码联合课程](natlife/code_course.py) 只训练训练分片，把代码批次累计到约 2,048 步后与 `wave107` 的语言、经历和记忆课程混排。这样代码更新约占三成，同时保留原有回放。后续通过 [代码训练入口](natlife/code_fit.py) 从已选定的 studio 父模型继续，允许提高 LoRA 秩与可训练参数。当前默认从已选定基线 `studio304` 以秩 400 继续。若 `studio384` 完成评估并通过改进门控，可显式改用该通过门控的父模型。

[独立评测](natlife/code_eval.py) 在开发集逐题贪心生成一次，每个提交仅在离线 Pyodide 中执行，并同时使用两套独立测试。报告记录解析率、完全通过率、生成长度与耗时。这个开发集用于跟踪合成课程迁移，固定高难题组仍单独报告。

## 验证记录

本轮最终整仓 Python 回归为 **2205 passed、3 skipped、1 deselected、1 warning、10352 subtests passed**。被排除项仍是工作区已有外部 Flutter 构建产物时不适用的 `test_ui_missing_friendly_page_and_disabled`，和代码蒸馏模块无关。

新增定向测试覆盖题面/签名解析、两实现两测试分离、重复测试拒绝、候选实现分歧拒绝、阈值确认、快照合并去重、固定目标重合筛查、私有训练导出、代码/回放混排和源码抽取。后续已修正 `code_eval` 将数据标签与运行标签混写的问题，并用独立 `code4_base304` 标签生成基线报告。代码专用 `studio400code` 训练已启动但尚未完成，固定高难题组仍没有独立提升证据，原 `independent_pass_upper_bound=0` 保持有效。
