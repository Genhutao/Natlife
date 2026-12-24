# 角色动作的发起方、接受方与短时回忆

本轮试验限于小猫角色。沿用[引语与动作](N1_WORD_EXCHANGE.md)的语言编码器，联合学习本轮的动作、互动类型和发起方。每个位置只读取本条输入。上文由是否在角色内、最近一次互动的类型和发起方表示。全程没有把历史聊天拼进提示词。

## 接受一条互动

同一句“换你了”如果跟在“我摸摸你”之后，要交换双方。如果前一条是“你摸摸我”，这次发起方仍是小猫。明确的回问可按互动类型越过最近一条无关动作查询。接受过的角色互动有独立的事件编号、根线索、发起方和时间，沿用上一轮的感受状态。角色演绎只产生场景效果，不代表现实中的身体动作。

一次复述不写入角色动作。一个追问不产生新的动作记录。“别碰我了”之后可以问刚才谁碰了谁。接下来的“换你”无法靠这次查询恢复已经中止的互动。指向同一动作的简短接续不能跨过其他话题、主动发言或角色改变。能回查的范围为九轮且短于 230 秒，接续的根线索限制为五轮且短于 150 秒。时间常数属于本轮实验设置。

## 训练与可复核结果

模型有 589,030 个语言读出参数和 126,003 个表达参数。首次训练后固定表达部分。每条开发表达分别配置 11 种场景，包含无角色对照，共 152 种说法。以下是同一套开发材料的重复评测。

| 轮次 | 训练行数，含不同条件 | 三个判断同时正确 |
| --- | ---: | ---: |
| [初训](natlife/results/train_n1_word_gesture.json) | 209,037 | 1,602/1,672 |
| [添加追问与否定](natlife/results/train_n1_word_gesture_v2.json) | 238,334 | 1,634/1,672 |
| [添加短句](natlife/results/train_n1_word_gesture_v3.json) | 324,039 | 1,662/1,672 |

余下的十次分歧都是“我没让你抱我”。开发标签将它交给其他语言能力处理。模型选择停止。原分数和标签保留。网页另测了停止和回查，结果不能合并到开发准确率。

- [DirectML](natlife/results/gpu_word_gesture_gest593.json) 在 Radeon RX 5500 XT 上与 CPU 对齐。三种判断各 1,672 个离散选择，表达部分 1,512 个位置。没有评测整页端到端 GPU 加速。
- 隔离网页完成[双向互动 48/48](natlife/results/word_gesture_browser_gest63.json)、[引语与角色 41/41](natlife/results/word_exchange_browser_gest63.json)、[短时焦点 57/57](natlife/results/word_use_browser_gest63.json)和[时序与感受 79/79](natlife/results/moment_browser_gest63.json)。场景检查覆盖来源、动作与角色等字段。正文仍需另读。
- 自动测试 445 项、297 个子测试通过。旧 API 的 15 组 57 步也已另行运行和检查。
- 额外三组自由对话共 21 轮。它能从手心动作切到用户摸小猫，回忆最近的方向，按要求停下，也能退出角色后回忆之前的低落。它漏听了“先别急着说教，抱抱我就行”的后半句，没有记下换成用户拥抱小猫。追问沉默被当成情绪好转，回到摸头的话题被错当成退出。现有表达每种组合只有三个训练目标。开放语言和任意角色迁移尚未达标。

## 复现

依赖[此前生成](N1_WORD_EXCHANGE.md)的本机权重。按顺序运行训练，已有的同名产物会阻止重复写入。以下端口用于临时测试，不读个人档案。

```powershell
python -B -m natlife.word_gesture_fit
python -B -m natlife.word_gesture_refine
python -B -m natlife.word_gesture_brief
python -B -u -m natlife.dialogue_web --port 18263 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --growth --topic n1_discourse_depth --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --practical-v2 --occasions --interaction --choices --reference --moments --word-use --exchange --gesture --outcomes n1_outcome_observed_edges
```

另一个终端运行浏览器与数值对照。需要本机匹配的 DirectML 环境。

```powershell
python -B -m natlife.word_gesture_browser --port 18263 --tag isolated1
python -B -m pytest -q tests/test_word_gesture.py
$env:PYTHONPATH=(Resolve-Path .tools/torch241).Path
python -B -m natlife.word_gesture_gpu --tag isolated1
```
