# 情感提问、短反应与角色连续性

本次更新用于 [本机聊天页](http://127.0.0.1:18082/)。保留最近两轮，温度 0。18081 的原 API 沿用原先的调度。

- 问“你爱我吗”后再催“回答我呀”，网页从当前话题回查最近的用户问题。不会把模型上一次误答作为原问题。没有可回查的问题时，页面请求澄清。
- 明确要求“只答能或不能”时，网页在能力提问分支传入回答格式。肯定和否定都由模型生成。未覆盖所有问法和其他类型的格式限制。
- 角色记录由用户指令更新。“别退出角色”保留角色，“不演了”退出。小猫、骑士、侦探、反派和一般伙伴分别训练了短互动。单独说“喵”不会创建角色。普通聊天中的惊叹和否定回归另一个分支。
- 问题选择、身份保持、话题边界和分支选择有规则参与。短反应分支只看当前短句，前文用来选择分支。小样本模板有复用，重复追问仍可能重复。结果不能证明广泛语言理解、主观体验或自主进化。

## 复现

先按 [运行说明](GALAXY_RUN.md) 准备 Adhara2、conversation40 和 roles36。分支训练覆盖 220 个模块，companion52 可训练参数 30,971,200，beat44 为 26,206,400，reaction48 为 28,588,800。六个阶段合计 1,255 条训练记录，按消息和目标去重后为 920 条。中间阶段回放部分先前样本。仓库包含数据、生成器和校验摘要，权重留在本机。

```powershell
python -m natlife.bond_practice
python -m natlife.companion_practice
python -m natlife.performance_practice
python -m natlife.interaction_refine
python -m natlife.reaction_practice
function Invoke-InteractionTraining($data,$name,$parent,$rank,$epochs,$lr) {
  python -m natlife.continual "natlife/data/$data.jsonl" "natlife/adapters/$name.pt" --parent "natlife/adapters/$parent.pt" --rank $rank --epochs $epochs --lr $lr --threads 6
  if ($LASTEXITCODE) { throw $name }
}
Invoke-InteractionTraining bond bond44 conversation40 44 3 0.000054
Invoke-InteractionTraining companion companion48 bond44 48 3 0.000045
Invoke-InteractionTraining companion_refine companion52 companion48 52 1 0.000012
Invoke-InteractionTraining performance performance40 roles36 40 3 0.000067
Invoke-InteractionTraining beat_refine beat44 performance40 44 1 0.000022
Invoke-InteractionTraining reaction reaction48 beat44 48 7 0.000055
python -m natlife.companion_eval natlife/adapters/companion52.pt
python -m natlife.dialogue_chain
# 在装有 Playwright 和 Chromium 的环境运行，先启动新版网页
python -m natlife.web_interaction
```

## 验证范围

[情感分支](natlife/results/bids_companion52.json) 的 34 项检查包括 14 道二选一。题目用于迭代，不能当做盲测。[闭环回归](natlife/results/chain_current.json) 的每轮承接真实回复，个别场景预置错误判断。人工检查了说话人、否定、换题、物品位置、情绪和角色。早期版本曾把“会想我吗”误标为关心，另一次生成“怎么啦，是说了想说”却通过关键词检查。已修正训练数据和检查条件。

[浏览器记录](natlife/results/web_interaction.json) 使用独立 Chromium 页面，关闭个人记忆。观察页面角色标志、回复和分支。用新问题追问家中沙发与中文聊天能力，先得到“不能”再得到“能”。普通语气与小猫扮演分别测试。

在 DirectML 环境执行 `python -m natlife.gpu_check natlife/adapters/companion52.pt --limit 40`，对另两个权重重复。[情感](natlife/results/gpu_companion52.json)、[角色](natlife/results/gpu_beat44.json)、[短反应](natlife/results/gpu_reaction48.json) 对比 Radeon RX 5500 XT 和 CPU 的贪心解码。只检验数值和 token 一致性。直接让角色分支做三加五会答七，正常网页分给短任务后答 8。强制这些分支回答项目记忆等跨领域问题也会失败。
