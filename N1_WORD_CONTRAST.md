# 在角色互动里区分一个人想要什么、拒绝什么

[本机试聊](http://127.0.0.1:18266/)可试“先别急着说教，抱抱我就行”，然后把发起方换成自己，再问刚才谁抱谁。上一轮[双向互动](N1_WORD_GESTURE.md)能读懂很多单句，但在这样的连续对话里，第一步经常只听到前半句。后续查不到拥抱也是这个原因。

## 模型如何处理一句话

[语言读出](natlife/word_contrast.py)沿用前一轮参数，加上逐字的范围监督。每个位置预测普通、当前保留、被否定或搁置三个标签。预测分布会改变主干汇聚时的注意力和最大值，动作、对象、场景类型的损失也会反向更新这个分支。模型同时看到本轮所有字。上文只给当前角色、尚未过期的动作类型及发起方。没有将前几轮压成提示词交给教师。读出部分 605,084 个参数，有限表达部分 126,197 个参数。语气和表达的覆盖仍受训练组合限制。

回到话题和询问经过都可以按概念找最近的相关互动。例如先摸耳朵、再夸、再玩，问“别谈玩具了，刚才我有没有摸过你”，网页从第 2 轮找回摸耳朵的记录，并列出角色、来源和本次问题三条依据。此时没有再做一遍动作。只有在预测的保留片段连续时才给出范围，范围只属于这一轮。人物的日常档案不会因为扮演而写入虚构的身体接触。

## 结果与分歧

[开发题](natlife/word_contrast_cases.py)包括复述、第三人转述、反问、交换发起方、倾听及回到先前话题。它与之前的单句题均按归一化文字排除。新表达 75 种、原表达 152 种，各重复 11 个环境，其中有一个普通对话对照。训练会参考开发失败设计新的语法，因此不能把这些数字当作开放对话成功率。

| 版本 | 含回放的训练行 | 复合请求三项都对 | 保留范围完全相符 | 旧题三项都对 |
| --- | ---: | ---: | ---: | ---: |
| 上一轮 | — | 374/825 | 无此输出 | 1662/1672 |
| [同时训练](natlife/results/train_n1_word_contrast.json) | 295,803 | 744/825 | 150/410 | 1643/1672 |
| [补足从句边界](natlife/results/train_n1_word_contrast_extent.json) | 350,664 | 797/825 | 290/410 | 1646/1672 |
| [重练短句及换向](natlife/results/train_n1_word_contrast_replay.json) | 396,329 | 811/825 | 258/410 | 1647/1672 |
| [区分反问和新请求](natlife/results/train_n1_word_contrast_request.json) | 497,820 | 818/825 | 273/410 | 1641/1672 |

分母 410 是标了范围的正例在角色内的重复测量。用模型选中的字组成字符串，忽略标点后比对。选对动作也可能漏掉语气词或取错修饰语。采用最后一版是因为实测能接住前文出现过的复合指令，且测试中的反问不再触发错误的接触。范围分数低于第二版。旧题 31 个分歧里 30 个来自“我没让你抱我”“听我说完”“我只想让你听我说”，原标签都期待交给其他模块，新版读成停止或倾听。旧标签和分母原样保留。

## 浏览器与设备

[组合互动 39/39](natlife/results/word_contrast_browser_verified66.json)、[发起方与回查 48/48](natlife/results/word_gesture_browser_verified66.json)、[引语与反馈 41/41](natlife/results/word_exchange_browser_scope65.json)、[短时焦点 57/57](natlife/results/word_use_browser_scope65.json)、[时序与感受 79/79](natlife/results/moment_browser_scope65.json)。均使用临时档案，断言包含实际操作、来源或角色等字段。已在小屏和桌面查看展开后的聊天。旧 API 另有 15 组 57 步，已逐组检查。448 个测试和 297 个子测试通过，构造空张量的旧测试有一条警告。

[DirectML](natlife/results/gpu_word_contrast_scope60.json)在 Radeon RX 5500 XT 上跑实权重，三个分类各 2,497 个决定、范围 47,443 个位置及表达 1,584 个位置与 CPU 一致。位置数包含填充。此项只证明本次输入的前向数值和决策对齐。

六组额外自由对话中，能跟住“我没有叫你安慰我呀，抱抱我就好 → 反过来 → 你就听着吧 → 刚才谁抱的谁”，也能在离开角色后指出先前低落的那一轮。还有几个明确失败。“怎么，又不吭声了”被错当成已经缓过来了。“我让你抱我了吗”未触发接触，却被下游接成了“当然可以”。“换你啦”在没有有效动作可续时可能退出角色。另有“能说说 9 乘 17 是让我干嘛的吗”没识别出乘法意图。此处的动作范围仍局限在所学的角色内，跨话题的通用语义还要另测。

## 复现

依赖[前一轮](N1_WORD_GESTURE.md)权重，各轮脚本拒绝覆盖现有训练报告。启动个人档案的页面只监听本机。浏览器检查会使用临时会话并核对日志与持久化都处于关闭状态。

```powershell
python -B -m natlife.word_contrast_fit
python -B -m natlife.word_contrast_extent
python -B -m natlife.word_contrast_replay
python -B -m natlife.word_contrast_request
python -B -u -m natlife.dialogue_web --port 18266 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --practical-v2 --occasions --interaction --choices --reference --moments --word-use --exchange --gesture --contrast --outcomes n1_outcome_observed_edges
```

在另一个终端运行检查。DirectML 需要匹配的 PyTorch 环境。

```powershell
python -B -m natlife.word_contrast_browser --port 18266 --tag repeat1
python -B -m natlife.word_gesture_browser --port 18266 --tag repeat1
python -B -m pytest -q tests/test_word_gesture.py tests/test_word_contrast.py
$env:PYTHONPATH=(Resolve-Path .tools/torch241).Path
python -B -m natlife.word_contrast_gpu --tag repeat1
```
