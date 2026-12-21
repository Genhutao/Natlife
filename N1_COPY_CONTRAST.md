# N1 复述语境对照实验

现有 n1_exact 把部分位置更正和第三人转述当成逐字复读。两条诊断句在原模型上分别给了 0.9801 和 0.9986 的复读概率。这会阻止后续概念层收到新事实。

## 训练与复现

从 `n1_exact` 分别试了单独对照训练和带原课程回放的训练。两者都冻结了重要的底层参数。范围模型从回放版继续训练。单个训练样本把相同内容放到更正、转述、外层复述请求和连续复读等不同语境，要求选择操作并定位准确边界。无须个人日志。训练命令会创建本机权重，已有权重时直接运行后四项。

```powershell
python -B -m natlife.verbatim_contrast
python -B -m natlife.verbatim_contrast_retain
python -B -m natlife.verbatim_contrast_scope
python -B -m natlife.verbatim_audit --name n1_exactcontrast_scope
python -B -m natlife.verbatim_contrast_audit --models n1_exact n1_exactcontrast_scope --tag n1_exactcontrast_scope
python -B -m natlife.verbatim_contrast_conversation --name n1_exactcontrast_scope
python -B -m pytest -q tests/test_verbatim_contrast.py
```

## 选择依据

| 模型 | 逐字一致 / 300 | 误接管 / 74 |
| --- | ---: | ---: |
| [单独对照](natlife/results/audit_n1_exactcontrast.json) | 242 | 1 |
| [课程回放](natlife/results/audit_n1_exactcontrast_retain.json) | 293 | 2 |
| [范围模型](natlife/results/audit_n1_exactcontrast_scope.json) | 274 | 0 |

保留范围模型作为[网页候选](N1_PARTICIPANTS.md)，因为错误复述会阻止概念层收到新事实。这项选择牺牲了部分逐字一致率。[更大范围的干扰](natlife/results/context_n1_exactcontrast_scope.json)仍有漏判，尤其是第三人传话 252/288、引述 270/288。

[新措辞对照](natlife/results/conversation_n1_exactcontrast_scope.json)中，普通更新维持 40/40，转述放行由 36 增至 40，选项问句放行由 26 增至 40，受限复读由 18 增至 28。各组分母均为 40。放行只代表保留了普通对话的处理机会。
