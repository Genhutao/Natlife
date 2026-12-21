# 多人物转述与教学关系

目标是让 Galaxy 从说话方向、受托人和收话人的多条线索中还原人物关系，支持跨轮补充、修正、换位及不确定性。引号里的原话由独立位置复制，能否声明第一或第二人称所指由模型学习。角色与内容只在当前会话的短时记忆中生效，模型给出的答复不能反过来充当证据。

## 本机复现

```powershell
python -B -m natlife.participant_frame_train
python -B -m natlife.participant_frame_voice
python -B -m natlife.participant_frame_train --curriculum vary --name n1_participant_frames_v2 --base n1_participant_frames --steps 3400 --seed 548102 --rate 0.00088 --size 32
python -B -m natlife.participant_frame_audit --name n1_participant_frames_v2 --verbose
```

事件模型继承本机 n1_polarity 词嵌入。训练目标包括关系族、变更方式、问题视角、四个跨度、语用人称和引语指称。训练语料独立生成。角色表达头的 66 条重构结果只衡量训练拟合。

## 组合与独立复测

第三轮加入人物槽位换序、独立的委托与转达子句、否定和情感干扰。运行第三轮需要上面的第二轮权重。

```powershell
python -B -m natlife.participant_frame_train --curriculum compose --name n1_participant_frames_v3 --base n1_participant_frames_v2 --steps 4400 --seed 121945 --rate 0.00077 --size 36
python -B -m natlife.participant_frame_audit --name n1_participant_frames_v3 --verbose
python -B -m natlife.participant_frame_transfer --name n1_participant_frames_v3
```

[固定诊断](natlife/results/participant_frame_audit_n1_participant_frames_v3.json)在人物方向、内容与证据三项都正确时才计分。能确定答案的 288 轮在三版里分别通过 83、151 和 216 轮。第三版清空历史后只通过 19 轮，去掉补充和改口通过 165 轮，去掉人称视角通过 192 轮。2,304 条普通和复读干扰中有 2 条触发了人物读取，均未声称已经确定关系。

[第三轮之后另写的问法](natlife/results/participant_frame_transfer_n1_participant_frames_v3.json)包含三组相关换名。已知关系为 59/90，含未知与放行的总成绩为 110/144。清空历史、去掉补充和改口、去掉视角时，已知关系分别为 6、52 和 50 轮正确。上述成绩只针对人物模块。

## 网页对话

在[持续回顾实验](N1_INCREMENTAL.md)的启动命令中使用 `--port 18161 --verbatim n1_exactcontrast_scope --frames n1_participant_frames_v3 --resumption n1_resumption`，替换原端口和复读模型。新发言权编码器仅在上一轮正在等待、倾听或有延迟回复时接手。加载前核对两个网络的循环参数。逐字复述保留优先级，角色互动保持独立。进入下一天时放下短期人物关系。

```powershell
python -B -m natlife.open_dialogue_audit --port 18161 --seed 842955 --tag participants
python -B -m natlife.attention_browser --port 18161 --tag mind61
python -B -m natlife.activity_browser --port 18161
python -B -m natlife.binding_browser --port 18161
python -B -m natlife.resumption_browser --port 18161
```

[38 轮实测](natlife/results/open_dialogue_participants.json)没有空答和逐字重复。传话开头能说清三人顺序和最后的更正，但引述上文请求换位时错答成安慰。授课组能互换老师与学生，缺少打结示范。找物能串联两个来源、解释和更正。情绪归属和纠错成功，口语倾听后可恢复提建议。假设生日、日常限制、数量和角色目标仍出现答非所问。独立发言测试中，送礼后可以正常打断接续，短句“你说我现在是什么感受”也有在明确说完之前就抢答的失败。自动信号不能用来计算通用聊天成功率。
