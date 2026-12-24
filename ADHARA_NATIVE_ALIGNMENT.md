# Adhara2 原生记忆 v6 的线索对齐与容量

这是 [v5](ADHARA_NATIVE_TRACE.md) 的本机离线续训。模型从 `studio192` 的末层原生矩阵读取记忆，当前问题单独送入生成器。只使用合成材料与已有教学来源，未接入聊天服务或个人档案。

## 方法与隔离

- [新增教学代码](natlife/native_alignment_data.py)先抽取主体、条件和内容，再生成两种陈述与提问。保持事实不变时可以交换句式。更换事实值时提问逐字相同。更换主体或条件时同时修改陈述与提问。另有同处、分处、消息来源、否认、假设与引文的对照。
- [训练入口](natlife/native_alignment_fit.py)校验 v5 权重、训练来源与探针报告。原有相同线索的配对损失继续使用。模型还要让正确边界和读写意图的分数领先最强竞争项，目标分差 2.5。推理仍用原来的 `PhaseTrace`、0.50 读写意图门槛、0.32 记忆信号门槛和 2.25 残差增益。每次经历只更新原生矩阵。推理没有增加对象表或答案候选。
- 旧回归的经历、提问、干扰项、未写入对象的控制提问和拒写样本只用于生成排除指纹。NFKC 规范化、转小写、仅保留字母数字后做 SHA-256。新增训练的两个输入位置都须避开排除集。v5 父权重已见过熟悉组的 36 个问法，这个历史重合保留在清单内。失败类型影响了课程设计，旧回归不能视为盲测。
- [额外保留组](natlife/native_alignment_probe.py)在 v6 训练已启动且尚未查看新结果时固定。v5、v6 各自重新启动进程，使用同一批输入。全部输入会与该版本完整训练清单的两侧比对，有任何归一化文本重合就停止。短语、词汇和语法仍可能相似。题型由开发者选取，不能代表开放对话分布。

## 结果

本轮[续训](natlife/results/native_trace_fit_v6.json)更新 722,611 个读写器参数。3,750 步中有 430,930 条监督行和 178,025 对配对样本，均按训练出现次数统计。原生矩阵的读出路径在全部步骤中收到梯度。推理时只给当前问题，按完整生成结果计分。每对题换掉经历中的目标，需同一句提问在两种经历下都答对才得一分。

| 同问异答 | [v5](natlife/results/native_trace_probe_v5.json) | [v6](natlife/results/native_trace_probe_v6.json) |
| --- | --- | --- |
| 熟悉问法，父版本已接触问题 | 36/36 | 36/36 |
| 原开发组新问法 | 23/36，单问 50/72 | 28/36，单问 57/72 |
| 原开发组口语 | 16/36，单问 38/72 | 14/36，单问 35/72 |
| 额外保留组 | 11/24，单问 22/48 | 10/24，单问 20/48 |
| 原开发组非事实误写，越少越好 | 0/54 | 1/54 |

v6 的更正组在 0 条和 16 条干扰下均为 8/8 对。仅恢复两张矩阵后 8/8 个单问答对。消融组有 12 对，正常读取时 11 对答对。清除矩阵变化、还原原始 W1 或取消附加读取后，分别为 0 对。说明这些答案依赖权重变化。它不能证明跨日形成了稳定习惯。

### 近名、缺失与未发生的经历

[额外组 v5](natlife/results/native_trace_probe_v6_transfer_v5.json)和[额外组 v6](natlife/results/native_trace_probe_v6_transfer_v6.json)使用相同的 592 个输入，训练清单两侧匹配都为零。两者已知物品答对 11/12。问相似但从未写入的物品，均有 13/24 触发读取，21/24 生成非空文本。非空只描述生成行为，不能直接当作答对或断言。问“登山杖套”时取出了“登山杖”的地点，就是对象边界失效的例子。

72 个非事实分别有 12 和 17 个改变了原生矩阵。两版都将 12 个不确定说法全部写入，v6 还写入 5 个未执行的请求。不能把“请帮我收好”当成“我已经放好了”。

### 连续写入

| 写入事件数 | 最早八项答对 v5 / v6 | 未写入的 16 项中错误激活 v5 / v6 |
| --- | --- | --- |
| 8 | 8 / 8 | 2 / 2 |
| 24 | 8 / 8 | 10 / 9 |
| 48 | 6 / 7 | 13 / 13 |
| 96 | 1 / 1 | 13 / 16 |
| 192 | 0 / 0 | 14 / 15 |

后四档最近八项均为 8/8。这个过程只改变写入量，未控制现实时间间隔、重复练习或情绪显著性。它显示了干扰和近因优势，不能算可控遗忘。

原开发组两线程 CPU 的 v6 中位写入耗时 6.55 毫秒，生成耗时 262.47 毫秒，进程峰值约 2.96 GiB。口语、额外组及误写倒退，保留 v6 作为离线对照，未替换线上模型。后续优先让读写器学习区分“同一概念的新说法”和“字面接近的另一个对象”，验证没有证据时能否停止错误断言，并分别比较一次和多次经历在干扰后的保留率。

## 复现

需要本机 Adhara2 基座及分词器、`studio192.pt`、v5 读写器及以往公开报告。在干净副本的项目根目录顺序执行，已有产物会触发拒绝覆盖。冷启动步骤只保存两张原生矩阵，正常探针在另一个进程恢复。

```powershell
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
$env:OPENBLAS_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
$env:CUDA_VISIBLE_DEVICES='-1'
$env:PYTHONUTF8='1'
python -B -m natlife.native_alignment_fit --tag v6
python -B -m natlife.native_trace_probe --tag v6 --cold
python -B -m natlife.native_trace_probe --tag v6
python -B -m natlife.native_alignment_probe --tag v5
python -B -m natlife.native_alignment_probe --tag v6
python -B -m pytest -q -p no:cacheprovider tests/test_native_alignment.py tests/test_native_trace.py tests/test_native_clause.py tests/test_native_discourse.py tests/test_native_boundaries.py
```
