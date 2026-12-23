# 只靠记忆参数能否改变下一次回答

记录两个不同的模型实验。网页仍运行 N1。以下没有向聊天页加载新适配器或改动个人记忆。所有日期为模拟日期，输入全是合成文本。

## 原生 W1、W2

[成对测试](natlife/native_probe.py)每次先重置在线记忆。两段经历只改变一个目标，下一问完全相同。对照分别为不写入、写入后仅给问题、允许看到历史原文。只统计实际逐词生成的答案。

[秩 176 结果](natlife/results/native_studio176_624932_36_x1.json)中，144 次原生写入都改变了矩阵，去掉历史后答对 0/144，未写时也为 0/144。直接读到原文时，熟悉措辞答对 42/72，替换词汇和问法后 32/72。仅有参数变化、损失下降或候选分数变化都不能证明获得了正确记忆。

[下一轮训练](natlife/native_train.py)把在线写入放到计算图中。1,392 对经历在问句相同、事实不同的情况下学习答案和区分两边的词元，部分配对也学习有原文的条件，另回放 3,180 条旧任务。秩 192，220 个模块，114,355,200 个可训练参数。训练中记录的两侧间隔为正只看区分词的位置，最终仍需完整生成。文件、课程与恢复点相互校验。[重建清单](natlife/native_ledger.py)记录完整首句、会话和场景的重叠，另外统计只重复了末句的数量。

## 词表投影与记忆写入

[另一组实验](natlife/native_projection.py)给模型的输出层增加一个会话内低秩残差。N1 读取单条输入，预测读写、关系、对象、条件和值。每个方向包括 384 个地址参数和 1,664 个词元参数，可增加或移除。用固定随机基表示亚词，最多保留 12 个答案词元。旧句不进入下一问。权重可恢复词元，仍应视作个人数据。

每次匹配采用稀疏取向的加权读取，生成时给对应词元的分数增加最高系数为 64 的偏置。这种偏置通常主导回答。实验主要验证短答案的存取与归属。它没有修改 Adhara2 的 W1、W2，也不能证明基座独立学会了推理。投影钩子只应安装到隔离的模型实例上。

[第一批 48 组](natlife/results/projection_studio176_n1_native_binding_706292_48.json)里，熟悉句式有 48 组两边都答对，换词和问法后只有 1 组。随后用[扩展课程](natlife/native_binding_transfer.py)和[复核过的口语表达](natlife/data/spoken_lessons.json)分别继续训练。语料来自本地 Qwen3.5 4B Q4_K_M 的 216 批改写。教师只见合成例句。保留了 301 条事实或疑问表达、83 条非事实表达，另补 25 条对照。人物与物品在训练中重新抽取。教师没有参与测试、运行时回答或评分。

### 改变经历，保持问题不变

下表使用同一批新措辞的 60 对。三版逐项比对过观察、问题和目标，均一致。这 60 个问句在三个绑定器的规范化训练清单中均无整句命中，测过同类题后用于查错，语法可能相似。

| 读取器 | 找到地址 | 正确答案 | 两边都对 | 清空投影后正确 |
|---|---:|---:|---:|---:|
| [原版](natlife/results/projection_studio176_n1_native_binding_713905_60.json) | 10/120 | 7/120 | 2/60 | 0/120 |
| [扩展语序](natlife/results/projection_studio176_n1_native_binding_transfer_713905_60.json) | 42/120 | 30/120 | 14/60 | 0/120 |
| [口语与非事实](natlife/results/projection_studio176_n1_native_binding_spoken_713905_60.json) | 43/120 | 38/120 | 16/60 | 0/120 |

熟悉句式三版均有 60/60 组两边正确，但问句命中各自训练集的数量分别为 57、60、60。各自剔除了已出现的陈述，导致三组熟悉句式样本也不完全相同。

### 独立口语检验

[独立编写](natlife/spoken_holdout.py)的 36 对口语题及 54 条非事实输入，在三版训练清单中均无整句命中。[评分](natlife/spoken_probe.py)只读记忆投影，不经过语言模型。严格通过还要求问句和陈述实际对应同一正确对象与条件、生成词元完全正确且来源正确。提问和陈述同时认错人也可能碰巧读回正确词元。

| 读取器 | 认对问句 | 正确抽取陈述 | 答案与来源都正确 | 两边都对 | 非事实被写入 |
|---|---:|---:|---:|---:|---:|
| [原版](natlife/results/spoken_n1_native_binding_821795_3.json) | 26/36 | 5/72 | 4/72 | 1/36 | 14/54 |
| [扩展语序](natlife/results/spoken_n1_native_binding_transfer_821795_3.json) | 27/36 | 12/72 | 8/72 | 3/36 | 13/54 |
| [口语与非事实](natlife/results/spoken_n1_native_binding_spoken_821795_3.json) | 28/36 | 13/72 | 10/72 | 4/36 | 7/54 |

### 跨日与冲突

这组的巩固条件和半衰期由程序设定。一个偏好案例里，当天重复五次仍是一个方向。第 1、2、3 天出现也没有满足最小跨度。第 1、3、5 天各一次时，参数从 2,048 到 4,096。24 天后仍可用第 1、2、3 轮回答。在第 6 天更改偏好时，旧方向被清除，近期答案只来自第 4 轮。删除所有权重时基座还会编造爱好。不能把单个案例外推成一般学习或遗忘能力。

[扩展版](natlife/results/gpu_transfer_bind_1.json)和[口语版](natlife/results/gpu_speech_bind_1.json)均在 Radeon RX 5500 XT 对照 31 个模块。绑定器各用 6 条输入，读写、字段和位置决策全部与 CPU 一致。没有测试整个语言模型的 GPU 训练或端到端延迟。

## 本机复现

需要本机 Adhara2 与秩 176 权重、前代训练清单和 N1 绑定器。训练与报告按版本留存，已有同名文件时使用干净的实验目录。无需教师接口。口语课程直接读取已复核的合成材料。

```powershell
python -B -m pytest -q tests/test_native_encounter.py tests/test_native_projection.py tests/test_spoken_fit.py tests/test_spoken_holdout.py
python -B -m natlife.native_probe --name studio176
python -B -m natlife.native_binding_transfer
python -B -m natlife.spoken_fit
foreach ($model in 'n1_native_binding','n1_native_binding_transfer','n1_native_binding_spoken') {
    python -B -m natlife.spoken_probe --reader $model
    python -B -m natlife.native_projection_probe --reader $model --seed 713905 --count 60
}
python -B -m natlife.native_train
python -B -m natlife.native_ledger
python -B -m natlife.native_probe --name studio192
```
