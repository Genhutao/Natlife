# 当前说法、被撤销的说法和原生记忆

延续[写入与内容核对](ADHARA_NATIVE_COUPLED.md)。这组离线试验只在 Adhara2 的读写链路上运行。试聊网页 N1 使用另一套权重。参数、记忆能力和成绩均分开记录。

## 先确定哪一段值得记住

“先前听说某件东西在甲，刚刚确认在乙”包含两条指向同一物品的线索。只判断整轮是否为事实会把已撤销的内容也交给写入器。这里按三步比较。

1. [v4](natlife/native_amendment_fit.py) 继续训练事实状态编码器。状态判对仍可能有两条不同内容进入读写层。
2. [v5](natlife/native_revision_fit.py) 回到 v3，加入成对样本、旧样本回放和旧版判对时的分布约束。训练参数 693,080 个。保留 v4 的失败记录。
3. [v6](natlife/native_span.py) 在 v5 前面学习本轮短时注意，共 704,138 个新增可训练参数。三种输出为保留整句、提取连续范围和本次无可确认的陈述。联合训练左右端点和字符范围。训练 1,850 步，221,264 个不同输入。只有经过选择的片段进入同一套事实、地址和写入模型。[v7](natlife/native_witness_course.py) 再训练 1,050 步，增加旧消息、目击、事后澄清、转述、表演和质疑的成对对照。

写入后丢弃原句，保留最后一层原生快权重 W1 和 W2。测回忆时重置、重载，只提供问句。诊断记录中的原句和预期片段仅用于计分。当前单轮最多 95 个字符，一次只能择取一个连续片段。线索之间的跨日强化由既有快慢更新完成。这里没有让常驻基础语言模型跟随每条聊天自动重训。

## 写入判断与答案分别计分

写入对照以正例实际改变权重，负例在空白和已有权重两种条件下都不改变为通过。下列多组共享模板与实体，不能相加当作独立问题数。

| 版本 | 早期对照 /60 | 较难的范围 /48 | 更正 /48 | 旧非事实误写 /270 | 旧内容成对成功 /24 | 同义改写 /24 | 外部写法 /12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [v4](natlife/results/native_amendment_v4_probe.json) |60|27|未测|9|18|15|6|
| [v5](natlife/results/native_amendment_v5_probe.json) |60|36|18|0|17|15|6|
| [v6](natlife/results/native_span_v6_probe.json) |59|39|35|0|17|15|7|
| [v7](natlife/results/native_witness_v7_probe.json) |58|42|33|0|17|14|7|

对于六种物品各四种含有效事实的措辞，v5、v6、v7 依次写入 18、23、24 条。实际能召回且逐字答对的分别为 4、15、16 条。同组 24 条无事实对照分别误写 12、3、0 条。v6 的三次误写都含角色台词。[诊断](natlife/results/native_span_v6_swap.json)显示 v6 四次有依据却不逐字相同的回答均为“教室里”被读成“教室”。在编码角色和对象时已经丢失末字，不能归因于最终生成。未放宽逐字分。

## 两个物品交换地点

[双物品对照](natlife/native_span_diagnostics.py)把两种物品同时写入。重置后用同一份权重分别回答两个问题，再交换地点重做。每种表达共 8 对、16 个情境、32 个回答。括号为一个情境的两个问题全部答对数。

| 表达 | v5 | v6 | v7 |
|---|---:|---:|---:|
| 直接陈述 |24（10）|24（10）|24（10）|
| 先说反再纠正 |17（7）|22（8）|24（10）|
| 便签与现场核对 |6（0）|6（0）|6（1）|

v6 在更正后曾把校牌答到另一个物品的地点，v7 该组没有答串。但第三组仍有 26/32 无法凭据回答。无回答与记错的代价不同，二者都不计成功。

v7 拟合前另外留出[六种措辞](natlife/native_witness_cases.py)，八种物品共 24 个正例和 24 个反例。v6 到 v7 的正例严格回忆由 3 升到 8，负例误写从 8 降到 0，误报有依据从 8 降到 0。正例写入从 16 降到 11，过度保守问题仍然存在。此前双物品及范围试验已经用于开发分析。

## 跨日强化和遗忘

[同一份 v7 记录](natlife/results/native_witness_v7_probe.json)里，单日集中出现的八项到模拟第 24 天均未召回。跨四日重复后，到模拟第 24 天直接及间接提问分别为 8/8。加入干扰后仍是 8/8。把实时 W1 或 W2 单独移除，各自降到 0/8。未见过的地点和主体各八项均未声称有依据。立即改口后 8/8，但单次更正到下一次长间隔时仍无法召回。这里检验了少量同类经历的时间效应。真实跨月、复杂语义、同一时间多事件和陌生领域还需验证。

## 复现

需备齐前序实验的本地基座及检查点。在全新实验目录运行，下列脚本会拒绝覆盖同名结果。原始依据见 [v4](natlife/results/native_amendment_v4.json)、[v5](natlife/results/native_amendment_v5.json)、[v6](natlife/results/native_span_v6.json)、[v7](natlife/results/native_witness_v7.json) 及[测试](tests/test_native_span.py)。检查点与私人对话记录不随源码发布。

```powershell
python -B -m natlife.native_amendment_fit
python -B -m natlife.native_amendment_probe
python -B -m natlife.native_revision_fit
python -B -m natlife.native_revision_probe
python -B -m natlife.native_span_fit
python -B -m natlife.native_span_probe
python -B -m natlife.native_span_diagnostics
python -B -m natlife.native_witness_fit
python -B -m natlife.native_witness_probe
python -B -m pytest -q tests/test_native_span.py tests/test_native_coupled.py
```
