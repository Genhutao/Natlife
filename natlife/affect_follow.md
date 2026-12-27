# 情绪跟随读头

当前封装 `n1_affect_follow_c` 由 A、B 两个独立训练支路合并。A 使用 68,194 个规范化训练文本，B 使用扩展语料得到 82,039 个文本，合并权重参数 371,938。C 的检查报告为 `natlife/results/check_n1_affect_follow_c.json`，权重摘要为 `91091802d7aed802bde1c8dded6d8a1bbeab848b6fc5a1588791d1af45b013cb`。

本地复核包括复述、疑问、修正、安慰、倾听、建议、话题切换、静置和情绪反转。基础检查 64 条通过 62 条，独立反转 4/4，领域外退回 57/58，新增开放改写 8/14。开放改写有漏判，不能宣称已解决泛化。

可重建顺序如下。

`python -B -m natlife.affect_follow_fit --save n1_affect_follow_a ...`
`python -B -m natlife.affect_follow_fit --save n1_affect_follow_b --expanded ...`
`python -B -m natlife.affect_follow_bundle`
`python -B -m natlife.affect_follow_review --save`

训练使用单线程 CPU。训练文本与真实会话分离，报告记录父权重摘要和规范化重叠检查。模型读头只能提出当前轮情绪跟随动作，长期情绪状态仍由运行时接纳流程更新。当前边界包括疑问和话题切换的少量漏判，以及开放改写对新措辞覆盖不足。
