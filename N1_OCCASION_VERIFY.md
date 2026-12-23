# N1 如何核对一次经历

[经历的存储与查找](N1_OCCASIONS.md) · [对话入口](natlife/occasion_dialogue.py) · [核对模块](natlife/occasion_verify.py) · [单元测试](tests/test_occasion_verify.py)

## 有经历，未必有天气记录

在隔离档案中，先说“我昨晚跟阿雪在花鸟巷吃了豆腐汤。”，再问“我跟谁喝的汤？”，得到“那次是阿雪。”。第 1 轮同时支持食物类别和同伴。接着问“那天是晴天吗？”，得到“你之前没提到那次的天气，我不知道。”。再问“那个人是小梅吗？”，回答仍指向第 1 轮的阿雪。

另一段中，首轮明说了下雨。追问同样的晴天问题时，回答为“你之前提到的天气是下雨。”。问“那天没下雨吧？”也给出记录中的下雨，避免对否定问句单独回答“是”或“不是”。[逐轮证据](natlife/results/occasion_verify_final06.json)包含输入、来源、误写、否定标记和每轮公开回答。

### 哪些来源能证明什么

| 字段 | 含义 |
| --- | --- |
| `episode`、`episode_sources` | 当前命中的经历编号及其有效见证轮次。更正或补充后，编号与见证不一定相同 |
| 回答的 `sources` 和操作的 `trace` | 直接支持回答的字段及查找线索。未提天气时两者为空，即使已经找到经历 |
| `missing_reason`、`missing_field` | `field_not_recorded` 表示这次经历缺少所问字段，`missing_field` 给出字段名。没有找到相符经历时返回 `no_matching_episode`，证据不足时可返回 `unverified` |
| `verification`、`negated` | 候选值与已记录值相同、不同或未知，分别为 `same`、`different`、`unknown`。否定语气另存。不同只描述记录差异，不能推断两件事绝不可能同时发生 |

没有明说哪一次时，沿用现有的短期指向。跨日、过期、话题中断和重新加载档案都会使它失效。带有新条件时，只有实际查过的唯一入口和全部相符的条件才能把缺字段的结果绑定到某次经历。不能从另一顿饭的天气补齐空白。

## 读取与校验

[验证网络](natlife/occasion_verify_model.py)从本轮原句预测发言类型、目标、否定、类别、日期、天气、时段以及各字段边界。它看不到已存经历和期望答案。姓名、地点、菜名从定位出的原字串复制。运行时的取值来自原始数值记录。问“在树下跟我喝汤的是苏杭吧？”时，地点和食物限定经历，苏杭是待核对的人名。不能用猜测的人名先筛掉其他同伴。

泛称须同时通过句子读头和独立的食物类别读头。具体菜名沿用原词查找，没找到时不扩大到整个类别。前置条件不能因为当前指向某条经历而被覆盖。核对和反问不写入观察。明确的纠错仍交给原有会话处理。原读头高置信识别出的其他活动、心情和时间补充保留原有处理路径。这个范围控制修复了曾经误拦“排练合唱”的问题。

## 对照结果

均为本机 CPU 的隔离经历对话。每轮沿用实际返回的数值状态。测试未访问聊天档案、日志或在线教师。以下分数不衡量网页上其他模块的竞争，也不代表任意中文表达的正确率。

| 诊断 | 关闭核对 | v5 | v6 |
| --- | ---: | ---: | ---: |
| 两条示例链 | 0/16 | 16/16 | 16/16 |
| 显式条件与相似经历 | 4/21 | 21/21 | 21/21 |
| 36 组姓名、餐食和天气互换 | 0/180 | 180/180 | 180/180 |
| 转述、将来、其他说话人等应交还的输入 | 38/41 | 41/41 | 41/41 |
| 既有食物与活动回归 | 16/16 | 16/16 | 16/16 |
| 旧 48 段、71 问按对话入口严格核对 | 41/71 | 41/71 | 41/71 |
| 8 种前置问法，各 3 种天气、5 轮追问 | 9/120 | 75/120 | 120/120 |
| 144 组动词替换，应完全交还 | 13/144 | 138/144 | 141/144 |

前五组见 [v5 对照](natlife/results/occasion_verify_integrated05_bound.json) 和 [v6 对照](natlife/results/occasion_verify_final06.json)。合计 58/274 到 274/274。提问造成的经历改写由 41 次降至 0 次。160 个有候选或否定标记的比较另核对了值的关系和极性。开发过程中见过这些题型，11 问与早期合成课程归一化重合，首段的三个原句与全部互换题均未重合。

后三组见 [v5 迁移](natlife/results/occasion_verify_transfer05.json) 和 [v6 迁移](natlife/results/occasion_verify_transfer06.json)。所有问题与该验证网络的训练摘要均无重合。前置问法在 v5 后用于发现不足，v6 训练排除了原句，但有相似语法。这 120 问共用 8 种第一问，第一次没接住时，后续四轮都可能缺失指向。旧 71 问使用对话入口，不能直接与只测字面读头的 48/71 比较。

仍有两类明确的失败。旧题两次北坡滑雪，天气线索不够区分时仍答“下雪”，关闭和开启核对时这 71 问的每条输出与来源相同。动词替换测试只有吃饭经历，询问同伴是否参与制作、购买或盛汤。关闭时有 54 次错误肯定，v5 有 4 次，v6 仍有 3 次，均因“盛”而误答。比如问“谁陪我盛了粥呀？”时给出了同桌顾佳。这里只能证明一起吃过粥。

## 权重与复现

共享一个 740,571 参数的模型，六阶段连续训练，共抽取 1,448,000 条合成句，累计 1,386,493 个不同的归一化摘要。第一个阶段从随机权重开始，之后逐步加入其他说话人、目的否认、指代、地点和前置问法。最后一阶段同语法留出 3,200 句，全部标签和边界同时正确 3,179 句。1,226 条非目标句中有 3 次读取头误触发，与上面动词对照里的 3 次实际误答属于不同测试。训练记录包括种子、源文件摘要、父权重和训练集摘要。

[初训](natlife/results/occasion_verify_v1_train.json) · [对照](natlife/results/occasion_verify_v2_train.json) · [目的与指代](natlife/results/occasion_verify_v3_train.json) · [身份](natlife/results/occasion_verify_v4_train.json) · [条件](natlife/results/occasion_verify_v5_train.json) · [前置问法](natlife/results/occasion_verify_v6_train.json)

已有本机 N1 权重和词表时，`natlife.occasion_link.load(verify=True)` 加载可选网络，省略时沿用旧路径。训练器和评测器均拒绝覆盖旧产物。训练脚本读取[初始诊断](natlife/results/occasion_verify_initial02.json)及[修正前的迁移对照](natlife/results/occasion_verify_broad05_original.json)来排除同句，仅抽取合成提示的摘要，不用报告中的答案监督训练。重训需要保留这两份排除依据。权重保存在本机 `natlife/adapters`。

```powershell
$stages = @(
  'occasion_verify_fit', 'occasion_verify_transfer', 'occasion_verify_focus',
  'occasion_verify_referent', 'occasion_verify_conditions', 'occasion_verify_topics'
)
foreach ($stage in $stages) {
  python -B -m "natlife.$stage"
  if ($LASTEXITCODE) { throw $stage }
}
```

已有权重时从测试开始。重复运行评测请换用未使用的报告名。

```powershell
python -B -m pytest -p no:cacheprovider -q tests/test_occasion_verify.py tests/test_occasion_hint.py
python -B -m natlife.occasion_verify_audit --tag repeat06
python -B -m natlife.occasion_verify_transfer_audit --tag repeat_transfer06
python -B -m natlife.occasion_verify_transfer_audit --tag repeat_transfer05 --name occasion_verify_v5
```
