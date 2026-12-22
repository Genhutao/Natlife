# N1 多日经历中的结果与归属

## 旧版为何读到了反馈，仍然没有完整建议

[原回归](natlife/outcome_audit.py)的每段历史里，用户连续三天尝试两种办法。每段有六次独立反馈、一次指名比较和一次开放提问。交换两个办法的正负结果再测一次，提问、活动和做法不变。

第四版的间接说法有 446/768 条在读取阶段全部字段正确，按实际写入门槛只有 393 条正确、32 条误写、343 条没写。首日仅写对 39/256，模型常把自述开场当成转述。第二天有些身体恢复描述被当成心情反馈，第三天有 32 条肯定效果的反馈被反读成负面心情。提问也有边界错误，但把正确问题交给旧记忆仍然没有一次有效的指名比较。

旧报告的 `complete` 统计八句话都经默认读取门槛解析正确，第四版间接说法达到 1/128。实际写入另需类别置信度至少 0.96 和边界置信度至少 0.80。在这个门槛下，128 段间接历史没有一段六条都写对。开放题有时能凭单一做法给出方向正确的建议，缺少一起比较的另一方证据，不能视为来源齐全。

## 训练与对照

从本机 `n1_outcome_indirect` 开始，复用 [原训练器](natlife/outcome_train.py)。冻结原有字符向量，更新 244,703 个参数。每步 32 条合成语句，CPU 单线程。推断仍由 [Reader](natlife/outcome_language.py) 读取当前句，使用原始指针边界和置信度，无新增运行时词表。原有更新器、推荐下限和跨日条件不变。本次对话复测统一使用保留已达三日门槛争议项的开放选择逻辑。

[第一轮](natlife/outcome_observed.py)把本人叙述和转述组合到相似的活动与结果上，区分「没有做」与「做了但效果不好」，并在做法开头加入介词和方向词。[第二轮](natlife/outcome_observed_scope.py)加入亲属、同伴、后置更正、身体恢复、效果是否变化、情绪变化程度的组合。生成器回放早期课程，另用随机字符组成活动和做法以练习边界。这类句子有不自然之处，不等于自然聊天语料。

[第三轮](natlife/outcome_observed_edges.py)重新抽取有标注的位置，换入常用词、虚词和容易被误当成句界的字，额外区分结果描述中出现的比较词。部署只需使用 `--outcomes n1_outcome_observed_edges`。三轮分别为 [3,500 步](natlife/results/train_n1_outcome_observed.json)、[3,650 步](natlife/results/train_n1_outcome_observed_scope.json)和 [2,900 步](natlife/results/train_n1_outcome_observed_edges.json)。[确定性回放](natlife/results/outcome_observed_replay.json)核对训练源码、父权重和成品指纹。新生成的 321,600 条样本与 5,009 条不同的评测整句、92 对有标注的活动和做法均无精确重合。短语、常用字和早期训练材料可能重合。训练过程没有读取测试模块、真实日志或教师答案。

## 同一批历史的回归

[补充计分](natlife/results/outcome_observed_checks.json)中，写对要求活动、做法、评价方面、正负和操作全部正确且达到原写入门槛。误写统计达到该门槛却读错的反馈。「两问全对」同时要求六条反馈写对、两个提问字段正确、两次选择正确并各自引用全部六个来源。「两向全对」还要求互换反馈后同样成立。每行有 768 条反馈、128 段历史、64 对相反历史。前两版名称分别缩写为 spans 和 indirect。后三行为本次新增训练的各阶段。

|读取模型|普通写对 / 误写|普通两问全对|间接读对|间接写对 / 误写|间接六条写对|间接两问全对|间接两向全对|
|---|---:|---:|---:|---:|---:|---:|---:|
|spans|663 / 26|53|180|138 / 8|0|0|0|
|indirect|647 / 37|60|446|393 / 32|0|0|0|
|observed|707 / 0|95|556|491 / 66|15|12|3|
|observed_scope|674 / 17|76|684|642 / 46|56|40|18|
|observed_edges|717 / 0|79|746|710 / 0|80|61|28|

[原口径重测](natlife/results/outcome_history_n1_outcome_observed_edges.json)中，间接比较答了 69 次，69 次方向正确且来源齐全。开放问答了 84 次，方向正确 84 次，来源齐全 72 次。两类问题单独计算，互换反馈后两个方向都给出正确建议分别为 32 和 42 对，不保证两边都有完整来源。去掉权重、把反馈压到同一天、相隔 200 天或 12,000 轮时都没有推荐。后二者是更改计数的模拟实验。

选择最后一轮是为了减少间接表达的误写，同时保留普通表达的改善。第一轮在普通两问上表现更好，但间接误写达到 66 条。最后一轮对间接提问本身的正确解析从第四版 222/256 降至 198/256，不能把整段表现改善归为所有子任务都变好。

## 否定、转述和漏记

[原开发集](natlife/results/outcome_dev_n1_outcome_observed_edges.json)默认读取门槛下为 937/1,000，其中本人反馈 369/400 正确，未见已接收的错误反馈。网页写入门槛下，本人反馈写对 353 条，漏掉 47 条。第四版在相同写入门槛下写对 278 条、误写 17 条。两版在原来的 400 条无关或非本人输入上均无误写。

[另制的 1,664 条开发用例](natlife/outcome_observed_audit.py)中，十类非本人、否认、假设、引述、撤回或要求不要记录的句子共 1,280 条，第四版误写 258 条，最终版没有误写。384 条本人反馈里，第四版写对 180 条、误写 2 条，最终版写对 331 条，但误写增至 4 条，都把「很顶用」读成了负面。单独的 128 条结果正负对照中，最终版写对 126 条，无误写。以上数据用于定位和选择模型，只作回归。

## 选定权重后再测

[独立多轮结果](natlife/results/outcome_observed_dialogue.json)由 [对话试验](natlife/outcome_observed_dialogue.py)生成，未访问服务器或用户档案。正文只使用合成输入。每轮把组件返回的真实记忆传给下一轮，模拟第三天结束后只从数值档案重建。给定前置状态的建议后应答另列，不混进多轮分数。

|同一组 8 段、每段 22 轮|严格正确 / 176|本人反馈写对 / 96|误写|建议与引用正确 / 16|两向两问全对 / 4|
|---|---:|---:|---:|---:|---:|
|spans|103|72|8|3|0|
|indirect|129|87|8|10|1|
|observed_edges|168|96|0|16|4|

去气象站的一组历史中，赶车时建议爬南坡，想省力时改成绕水库。交换两种方法的结果后，两次建议随之交换。收到与之前相反的实际反馈后，开放追问显示冲突，引用第 5、6、11、12、16、17、20、21 轮。8 段对话都未接住「推荐这个办法的依据是什么？」这句变体，因此整段 22 轮全对的数量是零。

两项更难的检查限制了对这些结果的解释。

* 再换八项活动、四组结果措辞和两种提问时，最终版在 384 条反馈中写对 254 条、误写 44 条，第四版分别为 198 条和 42 条。最终版把 14/16 条「效果挺让人满意」读成心情，把 13/16 条「用掉了我不少体力」反读成省力。新比较题 38/64 解析正确，新开放题 0/64，三版均没有一段写齐六条。固定句式跨活动复用，不能把每一次失败当成独立的语言现象。
* 给每次应答配置同一个正确的前置建议，再单独测试不指名办法的反馈。最终版 96 条转述、否认等都没有误写，第四版误写 3 条。最终版 16 条真实反馈只接住 1 条，第四版写对 2 条、误写 1 条。跨日或超过两轮后都没有写入。这类应答仍然容易漏记。

## 本机复查

需要原有的 N1 基础、读取、更新和表达权重。前三条训练命令适用于尚未生成相应目标文件的目录。训练器会拒绝覆盖已有模型。后面的命令可使用本次本地权重直接复算。评测写入同名合成报告。

```powershell
python -B -m natlife.outcome_observed
python -B -m natlife.outcome_observed_scope
python -B -m natlife.outcome_observed_edges
python -B -m natlife.outcome_observed_replay
python -B -m natlife.outcome_observed_audit n1_outcome_spans n1_outcome_indirect n1_outcome_observed n1_outcome_observed_scope n1_outcome_observed_edges
python -B -m natlife.outcome_observed_dialogue n1_outcome_spans n1_outcome_indirect n1_outcome_observed_edges
python -B -m natlife.outcome_dev --name n1_outcome_observed_edges
python -B -m natlife.outcome_audit n1_outcome_observed n1_outcome_observed_scope n1_outcome_observed_edges
python -B -m pytest -q -p no:cacheprovider tests/test_outcome_observed.py tests/test_outcome.py
```
