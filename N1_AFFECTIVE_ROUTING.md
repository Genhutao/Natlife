# 自述情绪优先与共情追问路由

日期为 2026-12-29。真实巡检中“我今天被老板骂了，有点难过”被 `salient_memory` 先写成日记，导致已有的情感模型没有机会输出共情，后续“能安慰安慰我吗”又落成“不用谢”。

## 当前实现

- `affective_bridge.prioritize_self_affect` 只对高置信、第一人称、明确 `empathize` 的情绪自述启用情绪优先。日记仍正常写入，但普通事件确认不再压过情感输出。
- `affect_follow` 在通用 `turn_link` 前运行。上一条共情回复即使是陈述而不是问句，明确的高置信 `comfort` 请求仍可由已交付情绪迹承接。读回与修复仍要求清楚的上句问题和来源。
- `dialogue_web` 允许 `affect_follow` 在已启用 temporal affect、reception 和 verbatim 时载入，不再强制启用曾造成其他回退的通用 turn-link。
- 当前 18301 启动参数包含 `--affective n1_affective_temporal_situations --affect-follow n1_affect_follow_c --reception --verbatim n1_exactcontrast_scope`。

## 真实网页证据

当前入口为 [18301](http://127.0.0.1:18301/)，验证进程 PID 为 35552。证据见 [live_affect_empathy_2026_12_29.json](natlife/results/live_affect_empathy_2026_12_29.json)。

- 12 个独立会话输入“我今天被老板骂了，有点难过”。第一轮全部进入 `affective`，`signal=sad`、`action=empathize`、用户显著度大于 0.9。
- 第一轮仍写入日记，`occasions.recent=1`。情绪优先没有取消事件记录。
- 同一会话继续输入“能安慰安慰我吗”。第二轮 12/12 进入 `word_use/affect_follow`，12 条都不一样，其中前轮为陈述句的三种表层也全部成功，没有再出现“不用谢”或“不客气”。
- 第一轮共出现 3 种共情表达，第二轮出现 4 种陪伴或倾听表达。
- 第三方情绪“他说他很难过”进入 `acknowledge_other`，用户位置为 `unknown`，对方位置为 `sad`，没有把情绪挪给用户。
- 相关回归 105 项通过。

## 仍存在的缺口

第三方情绪之后的“你哭了吗”已由 [N1_EMBODIED_EMOTION_BOUNDARY.md](N1_EMBODIED_EMOTION_BOUNDARY.md) 中的自身能力语义入口修复。“谢谢你的陪伴”已由 [N1_GRATITUDE.md](N1_GRATITUDE.md) 中的直接致谢入口修复，有前文时“请复述我刚才说的话”可正确进入 `verbatim`。情绪模型对“我被老板骂了，很难过”这种省略“今天”的变体也仍可能误归为对方情绪。情绪路由改善不等同于证明主观感受或完整情感能力。

## 省略第一人称主语的复合自述

“我被老板骂了，很难过”中的难过者仍是说话人，但旧情感模型把后句误归给对方。`affect_scope.py` 只在这些条件同时成立时补出第二个“我”：主句从第一人称“我”开始，后句只有情绪修饰语和情绪词，没有第三人称、引述、假设或完整句，而且主句不是“我朋友、我同事、我的猫”等第三方便名词短语。

真实 18301 在 PID 33540 复测 8 个新会话。“我被老板骂了，很难过”全部进入 `affective/sad/empathize`，用户显著度 1.0，第一轮出现 3 种共情表达；追问“能安慰安慰我吗”8/8 进入 `word_use/affect_follow/comfort`，第二轮出现 4 种表达。“我朋友被老板骂了，很难过”“他说他很伤心”仍保持 `acknowledge_other`，不会把情绪挪给用户。报告见 [live_affect_omitted_subject_2026_12_29.json](natlife/results/live_affect_omitted_subject_2026_12_29.json)，相关回归 93 项通过。
