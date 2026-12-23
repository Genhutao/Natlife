# Adhara2 扩容与多轮线索读取

## 语言训练

使用本地 Adhara2 学生和已经复核的合成语料。各次训练都覆盖 220 个模块。每次从同一份留出集取 120 个目标，对照父模型和新权重。各次的留出集不同，仅作行内比较。

|子模型|训练条目|其中多轮|可训练参数|实际有梯度的参数|父模型负对数似然|新权重负对数似然|
|---|---:|---:|---:|---:|---:|---:|
|[秩 112](natlife/results/train_studio112.json)|6,178|4,793|66,707,200|59,825,920|[2.8311](natlife/results/free_studio112_studio96.json)|[2.7355](natlife/results/free_studio112.json)|
|[秩 128](natlife/results/train_studio128.json)|8,056|6,234|76,236,800|68,372,480|[2.8505](natlife/results/free_studio128_studio112.json)|[2.7588](natlife/results/free_studio128.json)|
|[秩 144](natlife/results/train_studio144.json)|14,870|11,525|85,766,400|76,919,040|[2.6813](natlife/results/free_studio144_studio128.json)|[2.6071](natlife/results/free_studio144.json)|
|[秩 160](natlife/results/train_studio160.json)|12,266|7,506|95,296,000|85,465,600|[2.3667](natlife/results/free_studio160_studio144.json)|[0.4940](natlife/results/free_studio160.json)|

秩 144 单独生成的 38 轮中，角色仍然对调。它把 9 枚棋子加上 12 枚当成了乘法，还先说不知道生日，接着给出没有依据的年月日。按相同的[保留线索试验](natlife/results/selected_probe_studio144_event_salience_52329_carry.json)评估，96 个场景里有 212/288 轮精确命中，全部有来源，输入合计 23,091 个词元。合成线索任务有进展，自由对话的错误仍需单列。

秩 112 和 128 各做了 38 轮不带 N1 控制器的自由问答。能看到改进，也能看到明显的反例。秩 128 在位置变更后答出了琴房和阁楼，但在第一个两步问题上建议去看图纸。它把守门人和自己要扮演的反派弄反，还在不知道生日时捏造了不存在的日期。秩 112 有时更愿意承认缺少日期，却在位置更正后仍答画室。新增权重保留为实验，不能凭训练损失下降宣布对话已经改善。

## 先分清记住与答对

每个场景连续问三个问题，上一轮学生的真实回答进入下一轮。解码上限 32 个词元，超过基座上下文容量的轮次保留在分母里。严格命中只去除两端空白和常用标点，既不奖励冗长猜测，也可能低估正确的完整句。包含目标且没有冲突候选的宽松统计另列在报告中。两种字符串统计都不等于理解。

[秩 112 原文与干预](natlife/results/long_probe_studio112_52329.json)中，全量回放精确答对 105/288，有 87 轮超长。借助生成器标签理想选取相关事件，精确答对 238/288。删去相关事件后只有 1/288。理想选取仅用于衡量差距，运行模型拿不到这些标签。

[学习式筛选器](N1_EVENT_SALIENCE.md)只在最开始顺序读一次材料，保留至多 16 个事件。在每个问题前按已出现的提问前缀重选至多 5 条。保留模式还会合并之前选中的事件并按原始顺序去重。两种模式均把缩短后的材料和真实问答交给学生。它们仍以短文本作为学生输入，未证明可以用权重完全替代文本。

同一批 96 个合成场景中，秩 128 的两种模式从 21,502 个事件保留 1,406 个候选，总体消耗如下。问答输入按每轮完整输入累计。

|模式|总输入词元|所需事件全部在场|来源集合恰好相等|精确答案|
|---|---:|---:|---:|---:|
|[每轮重选](natlife/results/selected_probe_studio128_event_salience_52329.json)|19,101|288/288|288/288|179/288|
|[保留先前线索](natlife/results/selected_probe_studio128_event_salience_52329_carry.json)|23,265|288/288|136/288|198/288|

额外保留先前线索帮助回答了部分省略问题，但路线题从 43/60 降至 40/60，转述与信念题仍只有 23/60。来源完整时也会答错。改写事实和问题后，第二版筛选器的[独立 300 轮](natlife/results/selected_probe_studio128_event_salience_v2_573217_carry_reword.json)有 246 轮找全来源，81 轮精确答对，81 轮都包含正确来源。这只能说明证据被送到学生面前，没有证明学生依赖了这些证据。

## 逐问核对

用 [逐问题诊断](natlife/selection_diagnosis.py) 从本地逐轮文件重算分组，先核对分母、全部来源在场数、精确命中和宽松命中是否与试验汇总一致。每一组选中的材料相同也可能产生不同答案，因此单独标出来源不足时的碰巧命中、带额外内容的命中和证据齐全时的答错。

信念题在同一版本的 20 段对话里，只有 1 段答对最内层的信念持有人，2 段精确答对原先相信的地点，20 段都能说出核实后的位置。保留早先的线索没有改变这三项结果。第二版在另一批改写题上对应为 0、1、6 段。改写后的第二问若按包含正确地点且不含冲突选项计，有 12 段符合。宽松计分仍不能判断是否把该地点归给了正确的人。两批题的措辞、种子和筛选器均不同。

## 同一问题只改变一条证据

把全部文本塞给学生时，[秩 128](natlife/results/long_probe_studio128_52329.json) 精确命中 100/288，[秩 144](natlife/results/long_probe_studio144_52329.json) 降至 87/288。两者都超长 87 轮，删去关键事实都降至 0/288。用标签挑出相关材料后，两者分别为 213/288 和 217/288。单纯增大秩并未解决长文本里的注意力分配。

固定问题改写、顺序和学生，秩 128 的[初版筛选器](natlife/results/selected_probe_studio128_event_salience_573217_carry_reword.json)找全 202/300 轮，精确 73 轮，65 轮同时找全且答对。第二版找全 246 轮，两版同时命中 55 轮，另有 26 轮由错转对、18 轮由对转错。继续用第二版固定材料，[秩 144](natlife/results/selected_probe_studio144_event_salience_v2_573217_carry_reword.json) 精确 116/300，115 轮同时找全且答对。信念持有人、相信的地点和核实后地点分别答对 5、1、15 段，第二项没有进步。

[配对检验](natlife/twin_probe.py)另写八类情境，在每组里只换一处决定性线索，第三种条件去掉该线索。每个版本都连续追问，沿用自己上一轮生成的答案。比较应改变的两问和应稳定的一问，分别记录误用对方答案和缺少信息时的命中。

[秩 144 的 80 组](natlife/results/twin_studio144_369147.json)共精确答对 128/480 轮。应改变的 160 对中仅 9 对两边都答对，83 对给出相同回答。应稳定的 80 对中有 25 对两边都答对。没有一组同时通过全部检查。能把关键片段选进来，离能据此改变判断仍有很大距离。

## 阅读、追问和证据变化

秩 160 使用 3,351 段训练材料生成的 7,574 条阅读样本、2,392 条成对场景和 2,300 条旧任务回放。共 1,940,045 个词元，训练 6,133 步。最初抽取的 120 轮只有 1 轮需要多条证据，104 轮的答案原文就在第一条输入里。为此用[回放工具](natlife/reading_replay.py)在全部留出对话中重新生成，每次追问都保留学生自己的上轮回答。两份报告记录了从秩 64 至 160 的训练集重叠检查。

| 逐轮或整段精确匹配 | [秩 144](natlife/results/reading_replay_studio144_studio160.json) | [秩 160](natlife/results/reading_replay_studio160_studio160.json) |
|---|---:|---:|
| 有答案的首问 | 97/476 | 340/476 |
| 有答案的追问 | 192/633 | 461/633 |
| 有答案，去掉材料 | 5/1,109 | 0/1,109 |
| 需要多条证据 | 6/18 | 12/18 |
| 全部轮次正确的对话 | 26/516 | 239/516 |
| 材料不足，答出指定短语 | 0/110 | 11/110 |

全部 1,109 个有答案的问题都能从第一条输入摘录答案。分开看，合成场景由 138/324 升至 324/324，另一组阅读材料从 151/895 升至 488/895。对材料不足的 110 个问题，秩 160 有 79 次匹配任一种已知的保留判断说法。这一宽松指标未检查解释是否正确。以上结果主要反映阅读能力，不能验证长期记忆。

同一学生直接读[全部长材料](natlife/results/long_probe_studio160_52329.json)时精确命中 66/288，输入 434,387 个词元，87 轮超出窗口。删除依据后为 0/288，按标签只给相关材料为 191/288。使用[学习到的筛选器，保留上一问线索](natlife/results/selected_probe_studio160_event_salience_52329_carry.json)为 237/288，输入 22,817 个词元，无超长。288 轮含齐依据，只有 136 轮没有多余来源。另一批[改写问题](natlife/results/selected_probe_studio160_event_salience_v2_573217_carry_reword.json)含齐依据 246/300，答对 146/300。

对照上文的 [80 组配对检验](natlife/results/twin_studio160_369147.json)，有依据时精确命中 246/480，应稳定的两边都对 65/80，应变化的两边都对 28/160。仍有 79/160 对回答相同，只有 2/80 组全部通过。[独立生成 38 轮](natlife/results/free_studio176_studio160.json)时仍会抢走用户的角色，更正后继续说旧地点，把 9 加 12 答成 12 枚，先说不知道生日又给出具体日期。该权重保留作实验。

下一轮采用[成对训练](natlife/choice_train.py)。先冻结[训练前对照](natlife/results/choice_replay_studio160_studio176.json)，覆盖 143 组、1,060 轮，逐轮精确 114 轮。应变化的 352 对中 19 对两边都对，其中最后一句完全相同、仅历史不同的 180 对中为 16 对。应稳定的 170 对中 16 对两边都对。另有 8 对无法按两种标准分类。整组通过 0/143。这是同一课程的新场景，需另测未参与训练的问法和自由对话。

## 成对学习后的迁移

[秩 176 的训练](natlife/results/train_studio176.json)从秩 160 继续，220 个模块共有 104,825,600 个可训练参数。共 14,644 条样本、1,331,732 个词元，其中 10,582 条是多轮对话。训练 7,322 步，3,290 个批次含成对对照。参数量和训练课程同时改变，无法把以下变化单独归因于扩秩。

| 同一留出集 | 秩 160 | 秩 176 |
|---|---:|---:|
| [同一课程，整组答对](natlife/results/choice_replay_studio176_studio176.json) | 0/143 | 98/143 |
| 末句相同，仅历史不同，两边均正确 | 16/180 | 133/180 |
| [旧阅读材料，整段正确](natlife/results/reading_replay_studio176_studio160.json) | 239/516 | 244/516 |
| 其中有答案的追问 | 461/633 | 471/633 |
| 缺少材料，命中任一已知保留判断表达 | 79/110 | 47/110 |
| [独立配对题，单轮精确](natlife/results/twin_studio176_369147.json) | 246/480 | 229/480 |
| 证据改变时，两边均正确 | 28/160 | 28/160 |
| 整组全部正确 | 2/80 | 4/80 |

[直接输入长历史](natlife/results/long_probe_studio176_52329.json)命中 80/288，87 次超长，拿掉依据后 0/288。[按短时注意力筛选并保留上轮线索](natlife/results/selected_probe_studio176_event_salience_52329_carry.json)命中且有依据 252/288，比原来多 15 题。共输入 22,687 个词元，288 轮找齐证据，136 轮没有多选。两种做法都给了学生原文，无法验证只靠权重回忆。

[另一次改写测试](natlife/results/selected_probe_studio176_event_salience_v2_573217_carry_reword.json)在独立的 300 题中，246 题找齐依据，只有 176 题有依据并答对，另有 1 题答对但证据不足。54 题漏掉至少一条依据，70 题找齐仍答错。路径类 60 题中找齐 19 题，答对且有依据 11 题。该组还改变了选择器和样本，不能将差距仅归因于换了措辞。

[38 轮无控制器对话](natlife/results/free_studio176.json)仍有臆测生日、混淆说话人和计算结果后添加无关内容。保留为实验权重，网页继续使用 N1。材料缺失时的退步和新问题上的低迁移率仍需解决。

```powershell
python -B -m natlife.choice_train studio176
python -B -m natlife.choice_probe --name studio176
python -B -m natlife.reading_replay --name studio176
python -B -m natlife.twin_probe --name studio176
python -B -m natlife.long_probe --name studio176 --count 96 --seed 52329
python -B -m natlife.selected_probe --name studio176 --count 96 --seed 52329 --carry
python -B -m natlife.selected_probe --name studio176 --selector event_salience_v2 --carry --reword --count 100 --seed 573217
```

## 复现

需要本地基座及对应权重。输出写入新文件，已有同名试验记录时需要另选种子或隔离工作区。报告只提交合成任务和聚合结果。

```powershell
python -B -m pytest -q tests/test_selected_probe.py tests/test_studio.py tests/test_event_salience.py tests/test_event_salience_v2.py
python -B -m pytest -q tests/test_twin_probe.py tests/test_training_recovery.py
python -B -m natlife.twin_probe --name studio144
python -B -m natlife.reading_replay --name studio160
python -B -m natlife.choice_probe --name studio160
python -B -m natlife.twin_probe --name studio160
python -B -m natlife.long_probe --name studio112 --count 96 --seed 52329
python -B -m natlife.selected_probe --name studio128 --count 96 --seed 52329
python -B -m natlife.selected_probe --name studio128 --count 96 --seed 52329 --carry
python -B -m natlife.selected_probe --name studio128 --selector event_salience_v2 --carry --reword --count 100 --seed 573217
```
