# 相似物品能否共享一段线索而保留不同地址

从[跨日记忆实验](ADHARA_NATIVE_VISIT.md)继续，调整读写距离后，三次把物品当成物品架的误认消失，但两组改写提问各漏掉两条有依据的记忆。改用最可能的备用边界后，七组共 120 次有依据的回忆全部答对，108 次缺失均未误认。新距离暂用于离线对照，未切换聊天服务。

[输入材料](natlife/native_metric_cases.py)在训练前固定，含 24 对物品，覆盖短名、长名、同前缀、内部单字变化和次序变化。216 条表述与 v10 和 confirmation9 的训练账本没有重叠。合成句式可能相似。另用全套旧题复查。

[训练](natlife/native_metric_fit.py)用 8,192 组独立抽取物品和地点的四句话，组成 49,152 对同物及异物比较。两个模型分别训练 1,200 步。归一化后的两个地址向量差记作 d。距离由 d 各分量平方的正加权和及一项低秩投影的模平方组成。相似度是距离取负再取指数。训练时往线索向量加入少量高斯噪声。对照只学习一个全局尺度。原有竞争阈值、遗忘规律、慢权重累积和语言生成保持不变。经验仍只保留在原生 W1、W2 中，旧权重可以直接重读。

| [开发集](natlife/results/native_metric_v1.json) | 4,096 对不同物品误配 | 2,048 对同物漏配 |
| --- | ---: | ---: |
| 余弦 | 307 | 36 |
| 1 参数尺度 | 37 | 65 |
| 12,800 参数低秩距离 | 37 | 68 |

训练后的距离降低了误配，也增加了漏配。这组数据不支持低秩距离优于一个尺度的结论。

[旧七组自由生成](natlife/results/native_metric_legacy.json)使用与[原回读实验](natlife/results/native_revisit_v10.json)相同的七组输入和 v7 备用读取。合计正确从 120/120 到 116/120，缺失时错误声称有依据从 3/108 到 0/108。两次更换地点沿用相同问句，在两组都漏掉了贝壳和滤镜。计数包括重复测试，不能视作独立样本。

[双向写入](natlife/native_metric_probe.py)还比较先写正例、先写相似物、只换读侧、只换写侧、改口、四天间隔复习和 24 天遗忘。[额外开发对照](natlife/native_metric_cross.py)只在备用读取使用最可能的端点，另把物品和架子分别写入不同地点。[成对测试](natlife/results/native_metric_pairs.json)中三种模型的正序、逆序、改口和跨日巩固均为 48/48。只写一次后模拟 24 天，三种模型对 24 项均不再声称有依据。换问法后，低秩模型漏掉一件画卷，另两种都答对。独立的这批样本没有证明更复杂距离占优。

[对原来出错的物品架做干预](natlife/results/native_metric_pointer.json)，将 16 件物品和各自的架子放在不同地点。原版覆盖了三条记忆，答对 29/32。只改读取仍为 29/32，其中三次错误变成三次不确定。只改写入、同时修改两侧或只训练尺度，均为 32/32。由此能定位写入时的错误合并，事后只改检索无法恢复被覆盖的值。

[交叉复核](natlife/results/native_metric_transfer.json)中，两套校准参数都用备用边界最可能的位置重读。两者在原七组均达到 120/120 且 0/108 误认。在新物品上，直接、改写、改口和四天复习后再过 24 天各答对 48/48，再模拟 360 天后均没有声称能找回。两者结果相同，后续更适合优先测试单参数尺度。多个实验复用了同一批物品，不能将各列相加当作新题，也不能据此证明一般性遗忘规律。

在本机已有 v7、v10、confirmation9、studio192 和 Adhara2 权重的环境运行以下命令。生成文件以独占方式创建。

```powershell
python -B -m natlife.native_metric_fit
python -B -m natlife.native_metric_probe --legacy
python -B -m natlife.native_metric_probe
python -B -m natlife.native_metric_cross
python -B -m natlife.native_metric_transfer
python -B -m pytest -q tests/test_native_metric.py
```
