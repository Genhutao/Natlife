# 反复确认一件事，会巩固什么

在同一台机器上，给 Adhara2 一件物品的位置。接下来三天各确认一次，换说法，并在句尾加上核对动作。模型重载两块记忆权重后，模拟再过 24 天，只给一次当前问题。旧编码器经常把“看过一眼”这类动作当作位置。两组各 16 条全错。新编码器两组各答对 16 条。这里检验的是合成的物品和位置关系。日期由实验时钟推进，结果不证明人类式记忆或自我意识。

## 原生参数和读写

[训练](natlife/native_visit_fit.py)从 v7 的同一帧编码器继续，更新 722,611 个参数，2,300 步。[记录](natlife/results/native_trace_fit_v10.json)统计 328,536 行呈现，含重放和变体。训练同时改变物品、部件、当前地点、原地点、核对动作和陈述依据，增加实体与值边界中最差位置的损失。训练时排除登记过的测试表述。确认是否可写入仍由同一 confirmation9 判断。它由 v7 派生，写入与生成模型不接收测试标签。体验只改变原生 W1 和 W2，见[短时痕迹、巩固和遗忘](ADHARA_NATIVE_PLASTIC.md)。时间常数和同日重复的处理由代码设定。

[旧编码器](natlife/results/native_visit_v7.json)和[新编码器](natlife/results/native_visit_v10.json)使用相同条件。旧组、新组各 16 个物品，表内按旧组和新组顺序列出。问法与模板有相似性，不能视为开放检索的准确率。

| 条件 | v7 | v10 |
| --- | ---: | ---: |
| 刚写入，直接问 | 16、16 | 16、16 |
| 刚写入，换一种问法 | 16、15 | 16、16 |
| 更正位置后问现在的位置 | 16、13 | 16、15 |
| 分四天使用原句，第 4 天之后再过 24 天 | 16、16 | 16、16 |
| 分四天用不同说法，跨进程重载再过 24 天 | 0、0 | 16、16 |
| 只写一次，或同日四次，24 天后仍能回忆 | 0、0 | 0、0 |
| 没提过的相近物件却声称有依据，越少越好 | 3、0 | 3、0 |

两版面对 96 条撤回、传言、假设和其他干扰输入，都没有修改已有记忆。v10 仍漏掉一次纠正，巧克力盒应该在教学馆，答成了西楼下。[跨领域检查](natlife/results/native_visit_v10_regression.json)中更换同一问题的事实后，两边都对仅 9/24 对，换说法和跨领域仍是主要差距。

## 换线索再读取

[备用读取](natlife/native_revisit.py)只在第一次没有证据时尝试一次。v7 独立预测问句的边界和关系，在两者同意领域且识别为查询时，映射到 v10 的地址空间，在原有两块权重中竞争。不会再查原话、另建一份记忆或刷新记忆年龄。它增添了一次可选的编码开销，何时重读仍由控制逻辑决定。

[实测](natlife/results/native_revisit_v10.json)中，在相同物品换两种地点的实验里，问句“我的某物得上哪儿去拿呀”引发边界错误。两组各从 4/12 提到 12/12。七组共从 104/120 到 120/120，但缺失时仍有 3/108 次把物品当成物品架。两组共用问句，因此计数包含重复项。[读写距离与消融](ADHARA_NATIVE_METRIC.md)进一步分离相似物体和量化误读。

## 复现

需本机原先的 v7、confirmation9、studio192、Adhara2 权重和依赖。以下命令在项目根目录运行，输出使用独占创建，已有报告先使用独立副本。原始权重和用户对话不随报告上传。

~~~powershell
python -B -m natlife.native_visit_fit
python -B -m natlife.native_visit_probe --tag v7 --cold
python -B -m natlife.native_visit_probe --tag v7
python -B -m natlife.native_visit_probe --tag v10 --cold
python -B -m natlife.native_visit_probe --tag v10
python -B -m natlife.native_visit_probe --tag v10 --regression
python -B -m natlife.native_revisit_probe
python -B -m pytest -q tests/test_native_visit.py
~~~
