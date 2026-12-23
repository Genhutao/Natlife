# Galaxy 程序动作与变量绑定研究

**这是离线开发实验。** 固定高难题的独立通过数仍按既有证据记为 **0/20**，目标至少 **18/20**。本轮没有调用高难题组、读取密封题面或答案、接触教师端或改动在线模型。所有提交均由本机 CPU 生成。可执行性只通过项目现有的离线 Pyodide 0.27.7 Web Worker 判定。未在宿主 Python 中执行任何生成代码。

## 当前结论

有序课程的同生成器改写中，B 有 168/179 对两次都答对，C 为 170/179。改成人工编写的仓库描述后，只通过了 1/24 题，同输入的原表述可通过 23/24 题。继续训练后，D 在另写的比赛场景从 B 的 1/24 升到 11/24，仓库场景仍是 1/24。更换整个算法题族后，扩展的 24 题仍全部失败。各支模型单独计分，不拼接成功题目，不建议替换现有服务。

### 已完成的历史开发组

沿用 [typed_actions 的开发划分](natlife/typed_actions_course.py)。从课程中完全移出两个图与组合优化题族，再从其余四个题族各移出四个程序。原 24 题口径是前两个移出题族各 4 题，加后四族的 16 道改写题。另取这 16 题的原表述及移出题族的 16 道其他题。各行有重叠，不应相加。

| 已封存的分支 | 原 24 题整题通过 | 原 24 题命中样例 | 16 道原表述 | 同题改写 | 整族排除 24 题 |
|---|---:|---:|---:|---:|---:|
| 同分区重训的词片模型 | 3/24 | 219/672 | 8/16 | 3/16 | 0/24 |
| A 帧与变量绑定 | 10/24 | 341/672 | 12/16 | 10/16 | 0/24 |
| B 加语义因子 | 7/24 | 288/672 | 11/16 | 7/16 | 0/24 |
| C 扩大题面训练 | 7/24 | 288/672 | 11/16 | 7/16 | 0/24 |

[前三版的历史组核对](natlife/results/program_binder_historical.json)显示，按前三行顺序，16 对原题和改写同时通过的有 2、9、7 对。同时通过且两次均通过严格重合检查的有 2、8、6 对。原 24 题严格筛选后的整题通过上限分别为 3、9、6 题。

原 24 题中的 1 个参考程序在抹去常量值后与拟合语料同结构。保留原分母，同时检查提交与参考双方的重合。对完整排除的两个题族，四个模型分别只命中 0、4、11 和 11 个样例，总数 696。C 在历史开发组的整题、严格筛选和成对通过数均与 B 一致。这里没有一份通过整题的提交。课程内二次留出也不能等同于从未参与过历史研究的保密测试。

### 有序课程的 179 对题面

沿用公开合成课程的留出规则，去掉与全部上游教学实现同结构的题目。每个选定计划先取原开发表述，再用独立随机种子从已有语料生成器重述一次。每对复用同一组 24 个输入及期望值。第二个表述没有使用第三方独立语言来源，且若干题只在取模或无解值上有差别。不能把 358 次输入解释为 358 种新算法。

[第一组隔离判题](natlife/results/program_binder_dev1.json)共 827 次独立判定，[第二组](natlife/results/program_binder_dev2.json)与 [C 的单独验证](natlife/results/program_binder_dev3.json)各 414 次。所有已封存答案均重新生成，逐条核对输入、提交、测试向量、判题回执和统计。表中的“两次均通过”要求同一模型在两种表述下各自生成并通过，不包含重试。

| 分支 | 原表述整题通过 | 重述整题通过 | 两次均通过 | 严格去重后两次均通过 | 原表述命中样例 | 重述命中样例 |
|---|---:|---:|---:|---:|---:|---:|
| 词片对照 | 65/179 | 76/179 | 42/179 | 41/179 | 3,030/4,296 | 3,064/4,296 |
| A | 116/179 | 118/179 | 103/179 | 103/179 | 3,626/4,296 | 3,600/4,296 |
| B | 171/179 | 171/179 | 168/179 | 168/179 | 4,208/4,296 | 4,156/4,296 |
| [C](natlife/results/program_binder_dev3.json) | 173/179 | 172/179 | 170/179 | 170/179 | 4,228/4,296 | 4,184/4,296 |

[按结构聚合的复核](natlife/results/program_binder_comparison.json)还把取模或无解值不同的近邻任务放到一起。按抹去常量后的语法树得到 137 组，要求组内每个变体、每种写法都通过，旧模型、A、B 分别通过 26、74、127 组。只按输入视角、计量方式、筛选条件和汇总目标分组得到 74 组，分别通过 6、34、66 组。[C 加入后的同组对照](natlife/results/program_binder_comparison_c.json)显示，C 通过 129/137 个语法树组、68/74 个关系组。

B 在原表述中 7 题答错、1 题未提交有效程序。另一次重述中 6 题答错、1 题未提交有效程序、1 题超时。其余分支在此组未超时。

以下为**静态动作完全匹配**，只检查按词法作用域规范化后的动作串。等价实现也可能得到不同的动作串。A 在原表述上 111 份动作完全匹配，其中 91 份也命中原来仅按标识符统一改名的结构检查。两种规范化对局部同名变量的处理有别。

| 生成分支 | 原表述 | 另一次重述 |
|---|---:|---:|
| 同分区重训的词片模型 | 61/179 | 74/179 |
| A | 111/179 | 117/179 |
| B | 170/179 | 170/179 |
| B 推理时关闭条件注意力 | 43/179 | 40/179 |
| B 推理时关闭语义因子 | 0/179 | 0/179 |

A、B 移除题面、相对名绑定分数或同时移除帧特征与相对名绑定后，两种问法上都没有完全匹配的动作串。A 单独关闭条件注意力也降到零。这里是对**已训练**网络的输入干预，可能造成训练分布外的行为，无法据此断言每个部件单独重训的收益。[A 与旧模型静态报告](natlife/results/program_binder_dev1_diagnostics.json)和 [B 的静态报告](natlife/results/program_binder_dev2_diagnostics.json)还记录了第一处动作分歧、可解析性检查和前缀长度。

### 新叙述与单因素对照

[仓库叙述压力组](natlife/program_binder_shift.py)先按题面语义因子、参数个数和程序结构选择 12 对公开开发任务，再为它们另写同一背景的题面。每次只改变核算表达式、筛选条件或输出统计方式中的一项，各 4 对。[仓库压力组判题](natlife/results/program_binder_contrast.json)封存并重放核对了 72 份提交。每一对共享全部输入，12 对的期望输出都至少在一个输入上不同。旧模型、A、B 分别通过 0、0、1 题，在 576 个样例上分别命中 0、39、37 个。三版都没有同时通过同一对中的两道题。B 出现 15 次运行异常和 4 次超时。该组重用了有序课程中的组合，不能加到 179 对之外。

### 将定义、条件与目标分开表述

上面 24 道题的失败表明，同一题面生成器下的重述测试偏乐观。后续 C 和 D 都以 B 为底，严格冻结生成程序的 1,275,908 个参数，只更新 358,364 个题面读取参数。两次训练都核对了所有非读取参数逐张量不变。以下压力组已参与开发诊断，不能当作再次盲测。

- [C 扩写训练](natlife/program_binder_surface.py)使用工程内已有的多种题面、相互冲突的附加要求和局部词义训练材料。72,694 个正例、18,535 个不属于有序操作课程的例子、4,499 个局部标签，共 95,728 条。计划种类仍为拟合区的 1,234 种，没有新增源码或留出组合。[训练 9 轮](natlife/results/program_binder_c_training.json)，用时 341.52 秒，单进程峰值 701.7 MiB。
- [复用压力组的判定](natlife/results/program_binder_contrast_c.json)中，C 通过 2/24 题，成对通过 1/12，命中 125/576 个样例。12 题有运行异常，4 题超时。宽泛增加表述仍不足以处理这组描述。
- [D 的跨句练习](natlife/program_binder_bridge.py)进一步从拟合区的 1,151 个有效组合构造 25,322 条新问题。每题从通用场景出发，定义中间数值，在其他句子给出筛选条件和汇总目标。与 26,243 条已有训练材料合用。训练脚本不导入仓库题面、比赛题面或评测结果。[D 训练](natlife/results/program_binder_d_training.json)共 8 轮，耗时 252.69 秒，单进程峰值 584.3 MiB。[D 的仓库压力组](natlife/results/program_binder_contrast_d.json)仅通过 1/24 题、0/12 对，命中 107/576 个样例，出现 13 次运行异常和 4 次超时。相对 C 有退步，不能据训练准确率推荐替换。

[同输入对照](natlife/program_binder_transfer.py)把仓库题一一还原到相应的原表述，并用仓库组的同一批向量重新判定。此外，从开发集中另选 24 个与仓库组没有重复语法树族的组合，比较原题及独立拟写的比赛场景。选题只看拟合划分和关系标签，固定种子，不参考模型答题结果。每种题意的两个场景共享测试向量。比赛题与仓库题的语料都由本轮实验者编写，无法作为第三方保密评测。

[同题同向量的隔离结果](natlife/results/program_binder_matched.json)如下。总共 24 道仓库题、24 道比赛题，分别与本身的原表述配对。两组不叠加。新表述通过的每一题，原表述也通过了。

| 分支 | 仓库原表述 | 仓库叙述 | 比赛原表述 | 比赛叙述 | 比赛叙述命中样例 |
|---|---:|---:|---:|---:|---:|
| B | 23/24 | 1/24 | 24/24 | 1/24 | 39/576 |
| C | 23/24 | 2/24 | 24/24 | 6/24 | 360/576 |
| D | 23/24 | 1/24 | 24/24 | 11/24 | 414/576 |

C 和 D 新增训练材料与原开发集、仓库及比赛题的原文、变量名归一结果和分词前文本均未发现重合。比赛场景中改变题面读取参数有效，仓库场景仍接近全部失败。两组沿用公开课程的操作类型，不能将改写成功算作新算法。D 是定向试验，评测范围限于两组新场景、各自原表述及读取参数检查，没有把 D 纳入完整课程成绩比较。

[封存后的题意检查](natlife/results/program_binder_language.json)显示，D 在仓库与比赛描述中都能识别 24/24 个计量表达式和参数个数，筛选条件只认对 14/24 和 11/24。它将问题判为属于有序操作课程的次数分别为 6/24、21/24。读取层的支持度是连续影响解码的信号，没有直接拦截低分题。全部语义字段是否取到正确的最高分，与最终整题通过不是同一种指标。下一步需要分别验证支持度校准和开闭边界的理解，同时保留整族留出。

## 训练与生成

- [输入与语法](natlife/program_binder.py)沿用现有程序动作语法。每一步只看当前问题和已发出的动作。当前块的语句次序、父语句与父表达式、可见变量数、局部量数、循环与词法深度均在选择该动作之前取得。相对名绑定头区分当前帧及外层的形参、离最近分配位置的距离和读写方向。语法负责拒绝不合法的选择。单次贪心生成至多 420 个动作，失败保留空提交。
- [训练](natlife/program_binder_fit.py)把三组既有课程的历史拟合区再切出开发题，加入公开有序课程的拟合区。总计 23,130 个题面、2,886 份程序。词片对照使用全部材料。A 和 B 的动作训练舍去 30 份原语法无法安全编码的程序，再合并 3 个规范化重复，保留 2,853 份程序、23,011 条题面。词表和去重检查按舍去之前的全量拟合区计算。共 476,317 个动作位置，其中 27,149 个位置在相同前缀下存在不同后继，训练权重设为普通位置的 7 倍。每个程序随机抽两种问法，对齐输入表示，并预测局部动作转移的出现情况。
- [B 的语义预测头](natlife/program_binder_reader.py)仅由拟合区的题面学习参数个数和有序课程的局部关系标签。使用 23,130 个训练输入，含非有序课程的支持度负例。16 轮后固定 358,364 个参数。[B 的解码器](natlife/program_binder_factors.py)接收 12 个预测分布，并从头训练同一套语法动作。没有计划目录、参考实现检索、样例试跑、按题号选解、编译器生成或运行后修补。B 额外使用了有序课程的训练标签，不能把全部增益归因于帧结构。
- [同分区词片对照](natlife/program_binder_baseline.py)沿用原有训练器的随机种子、优化器和 50 轮设置，未读取旧模型的评测答案。A、B 均训练 52 轮，每批 40 个程序，种子 791593。两者的全部可训练参数在首批均连接到损失。首批梯度存在不能说明每个参数元素都得到过非零更新。

| 训练记录 | 参数总数 | 动作训练可更新 | 墙钟秒 | 单进程峰值 MiB |
|---|---:|---:|---:|---:|
| [词片对照](natlife/results/program_binder_recall_training.json) | 2,590,601 | 2,590,601 | 310.97 | 580.6 |
| [A](natlife/results/program_binder_a_training.json) | 1,265,444 | 1,265,444 | 776.58 | 657.8 |
| [B 的预测头](natlife/results/program_binder_reader_training.json) | 358,364 | 独立预训练 | 132.33 | 557.5 |
| [B](natlife/results/program_binder_b_training.json) | 1,634,272 | 1,275,908 | 751.36 | 663.2 |

时长包括各自的数据准备或读取时间。前两个动作分支各用两个 CPU 计算线程，其他训练只用一个。前期总计算预算为三线程，后续 C、D 和判题合计限制在两个 CPU 核内。峰值取本机进程的峰值工作集，不包含其他进程。没有使用 GPU。

## 核验边界

[评测入口](natlife/program_binder_run.py)先写每个问题的一份提交，核验模型、表述、源码和封存回执后才构造评测向量。每组最多 28 份调用项目原有隔离判题器。同一分支组内仅字节相同且题目索引相同的提交共用一次判定。结果保留所有分母。受限样例上的通过不能证明复杂度、任意输入正确性或算法原创。去重还核对规范化问法、原源码、标识符改名、词法作用域和抹去常量后的结构族。

本轮可交付文件范围为本说明、natlife/program_binder*.py、tests/test_program_binder*.py、natlife/results/program_binder*.json。权重、课程缓存、题面散列清单、封存、逐题判决、训练日志及诊断详情均只保留在本机 natlife/adapters/program_binder*。未改动现有模型、程序文件、API、网页或个人档案。该研究分支未连接到线上服务，移除专属文件即可停用。

## 从头复现

使用 Python 3.12、PyTorch 2.15.0+cpu、greenlet、psutil、pytest、Playwright 与本地 Chromium，以及工程自带 Pyodide 0.27.7 和已核验课程。请在没有同名新实验存档的副本中从头运行，不要删除原始记录。固定课程使用 18,432 个连续词项。若单独用很小的自定义语料构建词表，筛选后编号可能有空位，嵌入表需按最大编号加一分配。本机 23 项单元与权重检查均通过。缺失本地权重时，相关检查会跳过。

~~~powershell
python -B -m natlife.program_binder_fit a --threads 2 --epochs 52 --batch 40
python -B -m natlife.program_binder_baseline
python -B -m natlife.program_binder_reader
python -B -m natlife.program_binder_factors b --threads 2 --epochs 52 --batch 40
python -B -m natlife.program_binder_run all dev1 recall a
python -B -m natlife.program_binder_run all dev2 b
python -B -m natlife.program_binder_historical dev1 dev2
python -B -m natlife.program_binder_diagnostics dev1 recall a
python -B -m natlife.program_binder_diagnostics dev2 b
python -B -m natlife.program_binder_shift all contrast recall a b
python -B -m natlife.program_binder_compare comparison dev1 dev2
python -B -m natlife.program_binder_surface c
python -B -m natlife.program_binder_run all dev3 c
python -B -m natlife.program_binder_compare comparison_c dev1 dev2 dev3
python -B -m natlife.program_binder_shift all contrast_c c
python -B -m natlife.program_binder_bridge d
python -B -m natlife.program_binder_shift all contrast_d d
python -B -m natlife.program_binder_transfer all matched b=contrast c=contrast_c d=contrast_d
python -B -m natlife.program_binder_language_audit matched language
python -B -m pytest -q -p no:cacheprovider tests/test_program_binder.py tests/test_program_binder_factors.py tests/test_program_binder_transfer.py
~~~

已有封存而进程中断时，确认对应进程已经退出，再将上述评测入口中的 all 换成 judge。完整报告存在后使用下列命令，重新生成答案、核对来源和汇总，不再次执行候选。

~~~powershell
python -B -m natlife.program_binder_run audit dev1 recall a
python -B -m natlife.program_binder_run audit dev2 b
python -B -m natlife.program_binder_historical dev1 dev2 --audit
python -B -m natlife.program_binder_shift audit contrast recall a b
python -B -m natlife.program_binder_compare comparison dev1 dev2 --audit
python -B -m natlife.program_binder_run audit dev3 c
python -B -m natlife.program_binder_compare comparison_c dev1 dev2 dev3 --audit
python -B -m natlife.program_binder_shift audit contrast_c c
python -B -m natlife.program_binder_shift audit contrast_d d
python -B -m natlife.program_binder_transfer audit matched b=contrast c=contrast_c d=contrast_d
python -B -m natlife.program_binder_language_audit matched language --audit
~~~

