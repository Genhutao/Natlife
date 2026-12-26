# 跨日经历与临时权重

这条实验路径使用 Adhara2 和冻结的 studio208，在最后一层原有的两块临时矩阵上读写。它没有接入默认聊天页。每次写入只看到当下的一句话。提问时，解码器只收到当前问题，另通过记忆层的残差读入激活。冻结的词表头进行贪心生成。真实聊天、教师原始数据、模型文件与逐题输出不入库。

## 一条线索对应多段经历

- 读取网络从原句预测语义关系、人、可选物品、月日和结果的软边界。识别的意图含记录、撤销、替换、询问习惯和询问最近一次。日期由两段字符编码形成，目前只覆盖月日，没有独立年份。最近以观察写入顺序为准。
- 同一个语义地址可同时支持多个结果。每个结果使用四个神经元，最多 256 组。W1 的正交方向分别保存语义线索、叠加日期特征、循环状态和模拟经过的时间。W2 保存投影后的词元嵌入序列，最多 12 个位置。重载时不提供历史原文、人名表、序号或候选答案。
- 每次同地址的写入都会更新竞争者。一个 16 维 GRU 根据结果相似度、日期是否重叠和观测置信度，分别学出习惯、最近一次和保留概率。跨日至少两次才算倾向，短暂与重复经历的 5 天和 84 天是合成监督目标。默认没有真实时钟流逝。测试另行对矩阵施加时间步，支持不足时同时清除两块矩阵中的相应变化。
- 地址相似度阈值、容量、竞争、并列时弃答以及残差通路属于额外结构。缺少证据的回复来自一个学习过的固定不确定性向量。整个方案依赖明确日期、领域监督与短答案，尚不能据此证明开放语言理解、永久参数学习或人类式记忆。

## 固定开发集

使用与 [原模型对照](natlife/results/visit_effect_vis82.json)相同的 60 对经历，问题和最后的事件完全一致，只改更早的历史。每一侧都独立清空、写入，生成一次后仅把两块矩阵装入新的读取对象，再次生成。比较前后输出，并单列去掉首尾标点后的分数。测试输入的指纹从两轮新增训练中排除。第二轮的训练设计参考了开发集的失误，它不再是盲测。

| 路径 | 正确 / 120 | 两侧都对 / 60 | 两侧文字不同 / 60 |
| --- | ---: | ---: | ---: |
| 原写入路径 | 6 | 0 | 5 |
| [第一版](natlife/results/pattern_eval_v89a.json) | 80 | 34 | 44 |
| [第二版](natlife/results/pattern_eval_v89b.json) | 92 | 42 | 57 |

两版各自的 120 次矩阵恢复都复现了原回答。单次观察后的习惯问题各 120 次均弃答。经过 24 个模拟日，两版分别答对 80 条和 92 条，180 日后各 120 次全部弃答。测试脚本另外逐元素检查被清空的矩阵是否回到初始值。第二版依然出现把“凉皮和鸡翅”整个当成选中食物，以及把两名倾听者弄反的错误。

## 独立表述迁移

另一个作者在未读取课程、旧评测和模型输出时写成了 [40 对新情境](natlife/pattern_blind.py)。两次训练的样本集合均与 214 个独特的测试输入无逐句重合，且两版先分别封存生成结果，随后才评分。此后这些情境只能用于回归。数字按原严格标准报告，地点多出一个方位词也可能判错。

| 路径 | 总分 | 有答案 | 证据不足 | 两侧都对 | 习惯 | 最近 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [第一版](natlife/results/pattern_blind_v89a.json) | 27/80 | 19/65 | 8/15 | 8/40 | 15/40 | 12/40 |
| [第二版](natlife/results/pattern_blind_v89b.json) | 22/80 | 18/65 | 4/15 | 7/40 | 11/40 | 11/40 |

空矩阵两版均为 15/80。第二版扩大了语序、名称和从句的变化，新增课程来自合成参数替换，部分说法生硬。累计去重输入由 91,147 增至 225,824，独立表述上反而退步。两版都把末尾 80 句无关事件识别成了应写入内容。下一步需要增加自然叙述、不包含有效证据的普通事件、同一人物的不同物品和不同人物的相似遭遇。保留本轮负结果，不把第二版直接切换到聊天。

## 自然表达与线索对比训练

第三版用同一件经历的不同说法学习对齐地址。同一组另有一句只换人物或物品，要求地址分开。教师只收到本地合成的虚构材料。取回句子后，先核对字段，再换一批人名、活动和物品并随机打乱顺序，另起请求让同一个教师逐句提取关系、人物、物品、结果和问题时间范围。保留与原设定一致的解释。此方法仍可能接受同一教师重复犯的错误。

[首批归档](natlife/results/pattern_archive_narrative120.json)涵盖 120 组。结构校验后剩 1,382 句，复核保留 1,264 句。合并只改标点或槽名的版本后，训练 1,075 种说法，验证 155 种。该标准不保证语义模板完全分离。模型已有的合成课程继续混入，一句话的槽位可在训练时换成新的人和物品。

[读取训练](natlife/results/pattern_fit_days3.json)从第二版继续 1,400 步，每步 32 句，更新同一读取网络的参数。验证中的意图、语义关系及全部边界同时正确由 40/155 提至 125/155，原本无关的 47 句中被当成可写事实的由 40 降到 6。训练时用开头出现的日期，依然要求显式的月、日。

[同一组自然表述的整模回归](natlife/results/pattern_blind_v89c.json)答对 44/80，双侧都对 17/40，其中有答案的 37/65，证据不足的 7/15。此时已经看过旧错误，这组不再是独立盲测。两侧事件都在单句写入后丢弃，提问前只恢复两块临时矩阵。此原型未交付给默认聊天。

复现需要同一份本地合成台账与原始权重，按历史序号截止点读取，已有归档不会被改写。教师端可使用 `natlife.studio_collect` 的 `--narratives` 和 `--narrative-test` 模式，两次使用相同的起点、数量和种子。均经原有预算台账，批次、重试及未结算请求计入上限。

```powershell
python -B -m natlife.native_pattern_archive --tag narrative120 --end 145 --through 58251
python -B -m natlife.native_pattern_learn --archive narrative120 --tag days3 --steps 1400
python -B -m natlife.native_pattern_blind seal --name studio208 --reader days3 --gate d1 --tag v89c
python -B -m natlife.native_pattern_blind compare v89c
```

## 复核

需要本地的原始模型、native_trace_v10、studio208 和相应的摘要报告。下列训练与生成标签不能覆盖已有产物。已封存的两组盲测可重复运行最后的比较命令。

```powershell
python -B -m natlife.native_pattern_gate --tag d1
python -B -m natlife.native_pattern_fit --tag days1
python -B -m natlife.native_pattern_transfer --tag days2
python -B -m natlife.native_pattern_eval --name studio208 --reader days1 --gate d1 --tag v89a --threads 1
python -B -m natlife.native_pattern_eval --name studio208 --reader days2 --gate d1 --tag v89b --threads 1
python -B -m natlife.native_pattern_blind seal --name studio208 --reader days1 --gate d1 --tag v89a
python -B -m natlife.native_pattern_blind seal --name studio208 --reader days2 --gate d1 --tag v89b
python -B -m natlife.native_pattern_blind compare v89a v89b
```

## 扩大自然表达蒸馏后的结果

[独立批次](natlife/results/pattern_archive_narrative2400.json)排除试采，合成 2,400 组，2,398 组取得完整复核。两份结果不全的样本未补入。复核时打乱顺序并重映射字段。27,058 句中有 24,903 句通过，去重划分后训练 19,101 种、验证 2,721 种。合成和复核使用同一教师，仍可能有共同偏差。

[days4](natlife/results/pattern_fit_days4.json)与 days3 同从 days2 开始，运行 4,300 步。验证句的类别和各字段位置同时正确从 692 增至 2,604。在 831 句应忽略的材料中，误写经历从 701 降至 8。只比较单句读入时的表现，不能从中推断跨日回忆也有同样的提升。

| 读取器和基座 | 固定经历答对 | 两侧均对 | 自然经历答对 | 两侧均对 |
| --- | ---: | ---: | ---: | ---: |
| days3，208 | [101/120](natlife/results/pattern_eval_v89c.json) | 49/60 | [44/80](natlife/results/pattern_blind_v89c.json) | 17/40 |
| days4，208 | [100/120](natlife/results/pattern_eval_v89d.json) | 48/60 | [43/80](natlife/results/pattern_blind_v89d.json) | 16/40 |
| days4，224 | [100/120](natlife/results/pattern_eval_v89e.json) | 48/60 | [43/80](natlife/results/pattern_blind_v89e.json) | 16/40 |

这组自然经历已经用于诊断，此后只作为回归。两次 days4 在相同自然输入中均为有依据 35/65、无依据 8/15。两种基座的汇总一致，不能据此断定底层表征一致。固定经历中 120 次恢复和 60 次清空检查通过。24 日与 180 日为模拟时间。保留旧读取器。后续需将人、物和判据分别交换，逐步检查片段识别、交叉干扰和读出。

保留本机台账和原始快照时，可使用 `python -B -m natlife.native_pattern_learn --archive narrative2400 --tag days4 --steps 4300` 复现训练。使用上方评测命令时读入 days4，基座分别改为 studio208、studio224，报告使用新标签。

## 跨日事件的近义与反例

[days5](natlife/results/pattern_fit_days5.json)从 days4 继续训练 2,450 步，更新 714,282 个共享参数，新增 74,232 种输入。教师档案与本地构造的对照组混合。配对时保留人名和日期，改变谁在倾听、出行方式和目的地、事情是否成功等条件。归属明确的其他人和其他物品应有独立的地址，不能把亲属的事写到当事人身上。当前五种关系没有给只用亲属关系描述的人建立独立档案，相关语句按跳过处理。模型回答时不加载出题逻辑。

| 评测 | days4 | days5 |
| --- | ---: | ---: |
| 自然表达回归 | [43/80](natlife/results/pattern_blind_v89e.json) | [72/80](natlife/results/pattern_blind_v89f.json) |
| 上述两侧都对 | 16/40 | 34/40 |
| 新的竞争线索 | [37/80](natlife/results/pattern_compete_r96a.json) | [47/80](natlife/results/pattern_compete_r96b.json) |
| 有充分依据 | 19/60 | 27/60 |
| 证据不足 | 18/20 | 20/20 |
| 新题两侧都对 | 9/40 | 15/40 |

[新测试](natlife/native_pattern_compete.py)使用 10 个故事，各做 4 种干预，包含只改一个日期和只换一条支持证据的对照。两个版本都用 studio224、同一组题和相同的 d1。共同末句保持不动，快权重恢复后只输入问题，自由生成并去掉首尾标点比对。空白为 20/80。201 个不同输入与训练登记精确重叠为零，但反例设计与训练任务相似。两套题需要分开看。新题中倾听和放松两类均没有一对两侧都答对，集中出现漏记和错误边界。尚不能证明真实聊天中有普遍稳定的记忆。

已有本机权重及私有档案时，可用新标签复核以下命令。

```powershell
python -B -m natlife.native_pattern_learn --tag days5 --archive narrative2400 --parent days4 --seed 268951 --steps 2450 --contrast
python -B -m natlife.native_pattern_blind seal --name studio224 --reader days5 --gate d1 --tag v89f
python -B -m natlife.native_pattern_blind compare v89e v89f
python -B -m natlife.native_pattern_compete --name studio224 --reader days4 --tag r96a
python -B -m natlife.native_pattern_compete --name studio224 --reader days5 --tag r96b
```

## 写入内容的训练

[days6](natlife/results/pattern_fit_days6.json)从 days5 延续 1,800 步，新增 55,786 种输入。[训练批次](natlife/native_pattern_rehearse.py)中四句共享人物和情境。第一句给出一次经历，第二句换日改写，第三句改变结果或说话人，第四句只换掉关键内容。训练时让正确位置对应的词向量和结束标记提供监督，梯度穿过模型自己预测的软边界。比较写入坐标中差异最大的词元，要求改写后仍接近，替换关键内容后可区分。推理时无标准位置、目标答案或额外原文缓存。新语料和训练目标一起变化，未做等量训练的单因素消融。

| 同一基座与问题 | days4 | days5 | days6 |
| --- | ---: | ---: | ---: |
| 自然表达回归答对 | 43/80 | 72/80 | [73/80](natlife/results/pattern_blind_v89g.json) |
| 自然表达两侧都对 | 16/40 | 34/40 | 34/40 |
| 竞争线索答对 | 37/80 | 47/80 | [64/80](natlife/results/pattern_compete_r96c.json) |
| 竞争线索两侧都对 | 9/40 | 15/40 | 28/40 |
| 竞争线索有依据 | 19/60 | 27/60 | 44/60 |
| 竞争线索无依据 | 18/20 | 20/20 | 20/20 |

竞争线索题在 days5 后已用于诊断。days6 对两套题均检查原句隔离，仍按回归报告。倾听从 4/16 提高到 14/16，放松从 6/16 提高到 11/16。日期单独变化的 10 对中 8 对两侧都正确，最近一次经历只有 5 对两侧都正确。改写匹配仍会漏掉事件。这些检查覆盖五类合成关系，使用按事件顺序输入的模拟日期，未覆盖真实时间积累、任意顺序的补叙、无提示的自发调用或自由聊天的所有话题。

```powershell
python -B -m natlife.native_pattern_learn --tag days6 --archive narrative2400 --parent days5 --seed 268952 --steps 1800 --contrast --rehearse
python -B -m natlife.native_pattern_compete --name studio224 --reader days6 --tag r96c
python -B -m natlife.native_pattern_blind seal --name studio224 --reader days6 --gate d1 --tag v89g
python -B -m natlife.native_pattern_blind compare v89f v89g
python -B -m natlife.native_pattern_eval --name studio224 --reader days6 --gate d1 --tag v89g --threads 2
```

固定经历对照中，[days5](natlife/results/pattern_eval_v89f.json)与 [days6](natlife/results/pattern_eval_v89g.json)均为 101/120，两侧都对从 49/60 到 48/60。两个版本在模拟 24 日后各对 101 条，在 180 日后 120 次全部返回未知，恢复和清空检验通过。新训练没有在每组任务上同时进步。

## 跨天使用同一段经历

[聊天端读写](natlife/day_memory.py)把每个档案的经验保存在稀疏的 W1 和 W2 矩阵里。每个使用中的块占 4,096 个浮点数，最多 256 块。写入时给出当时的日历日期。查询只给当前问题。检查来源、撤回和重载时可用每块最近 12 个不同日期的轮次编号。此模块不持久化原句、提示词或 KV 缓存，网页的聊天日志和其他专家有各自的存储。

一次经历可以用来回答最近一次。习惯由跨日累积的学习门控判定。对同一天的输入，保留每块一个来源，重复出现不等于跨天确认。每天推进经过时间，用学习到的遗忘概率淘汰条目。读写时独占共享模型，结束即清空临时矩阵。档案只在版本和权重签名匹配时重载。这里更新的是个人临时权重，未把个人对话写入共用基座。按关系类型学习的五类事件是放松、口味、省力、找回物品和倾听。确认语由 [day_voice](natlife/day_voice.py) 学习选择，表达范围有限。

| 版本和父版本 | 开发完整匹配 /2721 | 无关输入误记为事件 /831 | 自然表达 /80 | 竞争线索 /80 | 固定经历 /120 |
| --- | ---: | ---: | ---: | ---: | ---: |
| days6 ← 5 | 2606 | 5 | 73 | 64 | 101 |
| [days7](natlife/results/pattern_fit_days7.json) ← 6 | 2505 | 81 | — | — | — |
| [days8](natlife/results/pattern_fit_days8.json) ← 6 | 2618 | 7 | 70 | 66 | — |
| [days9](natlife/results/pattern_fit_days9.json) ← 8 | 2612 | 10 | 72 | 67 | — |
| [days10](natlife/results/pattern_fit_days10.json) ← 9 | 2634 | 7 | 74 | 59 | — |
| [days11](natlife/results/pattern_fit_days11.json) ← 9 | 2630 | 5 | 73 | 65 | [108](natlife/results/pattern_eval_v89k.json) |
| [days12](natlife/results/pattern_fit_days12.json) ← 11 | 2626 | 3 | [73](natlife/results/pattern_blind_v89l.json) | [69](natlife/results/pattern_compete_r99l.json) | [104](natlife/results/pattern_eval_v89l.json) |

表中各套题已经反复使用，均按回归报告。空格标记未列结果。开发完整匹配检查角色、字段和跨度。误记为事件只统计跳过样本中的事件预测，不能代表其他所有误操作。days9 引入否认、限定撤回与更正。days10 让同一事实在有日期和无日期时都可学习。days11 从 days9 另行训练，保留 days6 在训练材料上判断正确的部分输出。days12 让软跨度形成的地址更接近标注位置应产生的方向。早期试验的源码摘要对应各自训练时的脚本，未改写旧报告。当前脚本对应 days12。

在 days12 上，自然表达两侧均答对 35/40 对，竞争线索为 32/40 对。在固定经历上，首次尚不能确认习惯 120/120，模拟 24 日后仍答对 104/120，模拟 180 日后回答未知 120/120。重载一致 120/120，复位一致 60/60。固定经历准确数相对 days11 下降 4。实际网页用独立测试档案完成 [写入、切换、重载和模拟衰减](natlife/day_profile_browser.py)。书柜与围巾相关的改写能够合并，部分撤回仍会被误解，复杂转交和跨容器问题也有失败。

~~~powershell
python -B -m natlife.native_pattern_learn --tag days12 --parent days11 --anchor days6 --archive narrative2400 --steps 3200 --seed 958460 --contrast --rehearse --dialogue --mixed --corrections --temporal --invariant
python -B -m natlife.native_pattern_blind seal --name studio224 --reader days12 --gate d1 --tag v89l
python -B -m natlife.native_pattern_compete --name studio224 --reader days12 --tag r99l
python -B -m natlife.native_pattern_eval --name studio224 --reader days12 --gate d1 --tag v89l --threads 1
~~~

这些命令需要本机父权重与存档，使用已有标签时会拒绝覆盖。启用跨日记忆时，在具有 growth 和 proactive 功能的网页服务上加 `--day-memory days12`。需要持久档案时再加 `--profiles`。网页测试仅在一次性测试目录中运行。

## 撤回和引用同一句话

[第 13 版课程](natlife/day_scope.py)在第 12 版基础上追加 3,200 步。训练时给同一条经历配上原句、撤回或引用语境，再对齐有无日期的两个版本。读写及遗忘阈值沿用原值。[训练报告](natlife/results/pattern_fit_days13.json)的开发完整匹配仍为 2,626/2,721，误记无关事件从 3/831 降至 2/831。

[对照](natlife/day_scope_eval.py)从同一组临时权重分别撤回最近的一条，或只要求翻译撤回指令。核对另一个取值是否仍在，引用前后两张矩阵是否逐项相同，并核对习惯和最近一次问题的答案及来源。结果从 [14/24](natlife/results/scope_eval_s101v12.json) 提高到 [17/24](natlife/results/scope_eval_s101v13.json)。各有三组含已见句子，按回归处理。新版在 12 组地点中完整通过 9 组，12 组口味中通过 8 组。剩余失败中，有六组把间接撤回理解成再次陈述。

同版[自然表达](natlife/results/pattern_blind_v89m.json)为 72/80，[竞争线索](natlife/results/pattern_compete_r99m.json)为 63/80，[固定经历](natlife/results/pattern_eval_v89m.json)为 103/120。三组相对第 12 版分别下降 1、6、1 条。保留第 12 版作比较，先隔离说话意图与记忆地址的更新，避免一项改进牵连另一项。命令沿用第 12 版的训练参数，并将标签换为 days13，父版本换为 days12，种子换为 983615，增加 `--scoped`。撤回检查可运行 `python -B -m natlife.day_scope_eval --reader days13 --tag s101v13`。已有结果时用新标签。
