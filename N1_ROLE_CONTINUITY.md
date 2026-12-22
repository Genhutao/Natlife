# N1 角色连续性与假设分支

本轮只调试已有目标的短时剧情。所有训练样本由本地合成程序产生。训练和回放都使用 CPU 单线程，没有调用外部模型、教师服务、用户历史或 GPU。网页和原 Galaxy 对话链的结果由集成测试单独记录。下列结果都来自独立角色专家，发言权、正式换角、复读和日常问答由主系统决定。

## 调用

建议网页设置 `--motives role_continuity_joint75 --motive-policy n1_role_goal_policy`。本机需同时安装这两个权重，读取器 SHA-256 为 `489381a09d927113ac9e11116dd90d20d18eca401f7d4971b6764c05ecf0d9ab`。明确传入名称，因为未指定时加载较早的 `role_continuity_avg50`。训练和审计命令会拒绝覆盖已有输出。

```python
from natlife.role_continuity import Continuity

motives = Continuity.load("role_continuity_joint75", "n1_role_goal_policy")
scope = motives.signal(previous, text, turn, day.toordinal(), active_role)
current, answer = motives.step(previous, text, turn, day.toordinal(), resolved_role)
if answer is not None:
    text_out, refs, details = answer.text, answer.sources, answer.report()
```

一轮中，主系统在最终确定角色之前可调用 `signal`。只有角色相同、同日、间隔 1 至 8 轮、事件无附带指针、各项最低置信度至少 0.95 的台词或真实退出才建议 `role_keep` 或 `role_exit`。弃权返回 None。新角色、回忆、复读、更正和沉默规则保留优先权。主系统须区分同一个 named 类别中的不同人，换人时清除旧状态。不要对被要求保持沉默的轮次直接发送回复，也要检查是否意外修改了剧情决定。

`step` 保留原 Motives 接口、8 轮时效、112 字输入上限、原指针长度和低置信复核阈值。状态不保存整段聊天。原先同意和拒绝只有实际决定一种含义，现在读取器另外学习假设同意、假设拒绝、解除旧障碍并改目标、结束预演四个事件。假设只在临时分支运行既有动作规划器，保留实际阶段、情绪和决定轮次。接戏能保留设想，回到原剧情可恢复此前的真实决定。不同条件下的目标变化使用两个独立标签。更换目标且旧障碍解除时，物品、决定、情绪和来源一起退出，下一次提供障碍时再建立联系。保留原障碍的目标改写仍走原有 alter 行为。未明确提到旧障碍是否解除时存在歧义。

## 训练、选择和失败

事件读取器继承原 `n1_role_goal_general`，保留原有位置与字符边界预测，增加 4 个事件标签。另一个小型字符输出头在 12 条目标表述上学习条件式与改目标的复制地址。动作仍来自原 `n1_role_goal_policy` 的状态转移。一个新增的动作输出头学习 17 个动作、每个 3 种措辞，原有单次解引用和地址数量检查保持不变。旧跨越动作把地址一概当作河名，遇到桥或船时会生成“过吊桥的桥”。新动作先说明这一带无法通行，再请求船只或打听可行的路线。训练里配对了桥梁、渡运设施、河道、陆路、身上的伤、物品破损、光照和方向等事件。推理代码没有对桥名、问题片段或地名分支。

|实验|结果及范围|
|---|---|
|[初次对话](natlife/results/role_continuity_first.json)|8 段各 14 轮，旧版 33/112，v1 为 81/112，v2 为 98/112。首轮改口同意、第二轮真实拒绝均曾在旧回放回退。|
|[扩展指针](natlife/results/role_continuity_revised.json)与[权重平均](natlife/results/role_continuity_average.json)|v3 达到 108/112，仍有一句承接问题在 4 个场景里遭遮字复核拒绝。v2 和 v3 等权平均达到 111/112，选为 avg50。|
|[冻结 avg50 后另写的 48 轮](natlife/results/role_continuity_holdout.json)|旧版 18/48，avg50 为 43/48，整段从 0/4 到 2/4。目标漏了“去”、愿意载人未接住、“还没结束”造成角色提前丢失。[重放五轮课程随机种子](natlife/results/role_continuity_overlap.json)共 450,400 次采样，48 条手写输入与重放文本在 NFKC 规范化并去标点和分隔符后没有整句重合。回放中动态引用上一条实际回答的内容不参与去重。此结论只覆盖当时的五轮课程。|
|[新通行测试](natlife/results/role_continuity_routes.json)|20 段共 120 轮。avg50 和仅换动作头的 motion 都是 6/20 段通过。给定已知动作时，设施相关的 48 条措辞从 8 条兼容到 48 条兼容。补训读取器后 travel 为 13/20 段，误判了部分被动句、破损处和物品边界。兼容性按指定冲突短语及物品出现检查，不能代替读懂每一句。|
|[被动句与改口](natlife/results/role_continuity_revisions_final.json)|原 120 轮开发题全过，但先前 8 段中同一个目标承接问句 8 次未被接住。新增 4 段共 28 轮首次比较，旧版 11/28，revisions 为 22/28。|
|[等权对照](natlife/results/role_continuity_joint_final.json)与[推荐组合](natlife/results/role_continuity_joint75_final.json)|最后一次以 travel 的 25% 和 revisions 的 75% 平均读取器，两个字符头权重相同。运行时只需一份读取器。旧 112 轮、48 轮和 120 轮分别为 112、46、120 轮正确。28 轮为 23/28，整段 3/4。这些题都已被查看过，属于开发回归。|

最终 28 轮里，原目标“去城里领取物资”的首字被丢弃，连续 5 轮出现“我得城里领取物资”一类病句。另 48 轮里未接住否认假设和一次追问。最终专家在角色外的 32 条干扰中没有介入，角色内的 32 条干扰中错接 2 条。它将他人有条件的承诺当成对方同意的设想，也会把要求安静错当成许可。旧 transfer 的 128 条干扰中有 8 条失败，同一问法复用 8 次。8 段的台词保持与退出信号各有 1 次低置信弃权，独立状态更新仍正确。这些短剧共享提示结构，不能当成开放式表演能力的证明。

整个实验中没有降低既有置信阈值或改写旧回放分数。开发期间整理过导入和格式，给训练器增加了后续阶段的命令行选项。因此早期日志里的源码校验对应运行时文件，不一定等同于最后的文件。对应权重和回放结果保留各自的哈希及独立文件。

## 复现

在仓库根目录、单独的本地权重目录中按下列顺序运行。需要已有的 N1 角色读取器、规划器和项目 Python 依赖。

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -B -m natlife.role_continuity_train
python -B -m natlife.role_continuity_train --base role_continuity_v1 --name role_continuity_v2 --contrast --rate 0.00042 --steps 2400 --seed 593711
python -B -m natlife.role_continuity_train --base role_continuity_v2 --name role_continuity_v3 --contrast --scope --rate 0.00039 --steps 2000 --seed 184232
python -B -m natlife.role_continuity_audit --tag first
python -B -m natlife.role_continuity_audit --names role_continuity_v3 --tag revised
python -B -m natlife.role_continuity_average
python -B -m natlife.role_continuity_holdout
python -B -m natlife.role_continuity_overlap
python -B -m natlife.role_continuity_motion
python -B -m natlife.role_continuity_travel
python -B -m natlife.role_continuity_routes
python -B -m natlife.role_continuity_travel --name role_continuity_revisions --seed 830177 --revision --steps 1060 --rate 0.00031
python -B -m natlife.role_continuity_final
python -B -m natlife.role_continuity_joint
python -B -m natlife.role_continuity_joint --more-recent
python -B -m pytest -p no:cacheprovider -q tests/test_role_continuity.py tests/test_role_goal_runtime.py
```

34 个本地测试通过，包含旧状态的兼容读取、信号弃权、跨日和换角隔离、假设与真实决定的来源、目标重置、表达中的地址及旧角色回归。若仅复测已经存在的推荐权重，可运行 `python -B -m natlife.role_continuity_audit --names role_continuity_joint75 --tag my_review`，再用另外一个新标签运行 `role_continuity_holdout` 或 `role_continuity_routes`。
