# N1 如何区分嫌慢、请慢一点和自己说得慢

2026-12-24 · [本机 18270 试聊](http://127.0.0.1:18270/) · [前版对照](N1_WORD_CONTRAST.md) · [研究计划](HANDOVER_PLAN.md) · [AGPL v3](LICENSE)

## 实际对话

旧版把“你说话好慢”当成主动要求减速，还回了一句“嗯，你先说”。新版本机实测给出的依据是“你嫌我回得慢，让你久等了。”正文为“等久了吧，抱歉。”接着问“我的意思是能不能快一点”，回答“好，我尽快回。”插入一句追问后再问“刚才我希望你快点还是慢点”，它能指回第 3 和第 5 轮。把开头的“你”换成“我”会转向照顾对方节奏。当轮判断和后续回忆的依据可以在顶部或消息下展开。

| 控制变量 | 实际观察 | 还缺什么 |
| --- | --- | --- |
| 转述和复述 | 复述对速度的评价不会替换已采纳的要求。问及先前要求时跳过引语 | 对“别人嫌我回得慢”的安慰还较笼统。回问“谁嫌我慢”可能混淆评价者和被评价者 |
| 改口 | 先问上次要快还是慢，再说“我说反了”，这次能串起第 3、4、5 轮。再次询问指回改口 | “你刚才听成我要你怎样了”仍可能要求补充线索 |
| 两条线索 | 先评价速度再评价长短，两个问题能分别指回不同来源 | “你说的没错”仍可能被旧分支当成质疑 |
| 角色和感受 | 退出角色后能回顾真实提过的低落。角色内语速要求没有跨角色延续 | “我不想听建议”在一组新问法里仍触发给建议。交还话权可能引起跳题 |

## 训练和短效专注

[阅读器](natlife/word_adjustment.py)从前版共享的字符与顺序表示开始，训练 618,883 个参数，读取当前输入和前一条有效反馈的概念属性。七组预测分别判断语义类别、是否依赖上文、讨论的维度、被评价的人、观察到的程度、变化方向和说话用意。当前输入最多 94 个字符。标签和属性需一致，再由[短时记忆](natlife/word_adjustment_session.py)核对角色、来源、撤回、日期和时效。同一次回查不会追加一条独立经历。该功能不会把一次抱怨直接写进长期权重。

可回查的反馈最远相隔 6 轮且不足 160 秒。近期 4 轮内，速度反馈可调节主动发言网络感知的沉默时间，实际计时、后台活动和发言决定独立。长度偏好仅在部分对话分支选择同一语义下完整生成的候选，禁止截句。语速与长短分开保存，两个偏好同时存在时，长度选择采用最近的有效反馈。这里没有加速硬件推理，也没有证明模型具有主观时间感。两个[表达网络](natlife/results/train_n1_word_adjustment.json)分别有 171,259 和 97,816 个参数，120 条回应和 108 条回忆是已知表达重建，语言多样性仍然受限。

| 阶段 | 本轮可采样训练行 | 语义对照 | 转述与人物 | 旧任务对照 |
| --- | ---: | ---: | ---: | ---: |
| [初训](natlife/results/train_n1_word_adjustment_read.json) | 150,123 | 132/150 | 未测 | 379/379 |
| [上下文对照](natlife/results/train_n1_word_adjustment_context.json) | 194,392 | 148/150 | 26/54 | 379/379 |
| [人物与方向](natlife/results/train_n1_word_adjustment_roles.json) | 228,870 | 148/150 | 47/54 | 379/379 |
| [情绪和日常负例](natlife/results/train_n1_word_adjustment_roles_context.json) | 183,572 | 148/150 | 50/54 | 379/379 |

各轮数据含重放与合成变体，数量不能相加当作独立样本。26/54 是人物训练启动前对同一组问题的测量。末轮重采样 120,301 行并补入 63,271 行。给 46 条无关或易误判的话分别搭配 5 种前文，正确退回其他任务从 194/230 变为 225/230。剩余五个错误都来自“甭提反应速度了”。新合成的混合验证集从 2,538/3,500 变为 3,466/3,500。保留的 150 条对照中错误也发生了变化，“你是慢性子吗”被误判为抱怨。用例由开发者编写，迭代时参考过失败现象，不能据此推算开放聊天成功率。

## 实测范围

- [九组网页 52 步](natlife/results/word_adjustment_browser_adjust62.json)和[角色交叉检查 39 步](natlife/results/word_contrast_browser_adjust62.json)的自动断言全部通过。前一个版本的交叉检查只过 37 步，原因是把“今天我过得有点糟”听成语速快，后续回忆失去依据。修复后退出角色仍能指回第 2 轮。上表中的自由提问暴露了断言以外的错误。
- [DirectML](natlife/results/gpu_word_adjustment_context62.json)在 Radeon RX 5500 XT 上对比同一份权重，900 个输入的 6,300 个分类决定、5,040 个回应位置和 2,592 个回忆位置均与 CPU 一致。位置含尾部填充。此处只测三个网络的前向计算。
- 原 API 另跑 15 组 57 步，逐组查看文本。偏好变更后的回忆仍有记录式措辞。新加的 `--foreground-slots 1` 仅让旧回归的常规对话、场景和纠错模型共用一个缓存位置，独立规划器保持加载。运行时会多次重新载入权重，默认启动不变。
- N1 的实测不能外推到 [Adhara2 原生记忆](ADHARA_NATIVE_SPAN.md)或[代码独立完成率](N1_PROGRAM_DEFAULT.md)。高难独立编程仍为 0/20，目标 18/20。

## 复现

沿用[上轮环境和本地权重](N1_WORD_CONTRAST.md#复现)。在干净输出目录中依次运行。训练和评测拒绝覆盖同名产物。使用本机档案的页面只监听本机，验证脚本单独使用临时会话。

```powershell
python -B -m natlife.word_adjustment_fit
python -B -m natlife.word_adjustment_continue
python -B -m natlife.word_adjustment_speak
python -B -m natlife.word_adjustment_roles
python -B -m natlife.word_adjustment_context
python -B -u -m natlife.dialogue_web --port 18270 --version n1_attentive --associative --proactive --turn-taking --facts n1_everyday --cast-view n1_discourse_dual --theatre n1_recipient --afterthought --stance n1_polarity --floor-name n1_participation --policy n1_revisions --reflection --scope --journal --growth --topic n1_discourse_depth --profiles --citation --verbatim n1_exactcontrast_scope --self-view n1_social_subject --affective n1_affective_temporal_situations --retention n1_durability --imprint n1_incremental --attention n1_attention_budget --frames n1_participant_frames_mix --resumption n1_resumption_boundaries --quantities n1_quantity_context --motives role_continuity_joint75 --motive-policy n1_role_goal_policy --reinstatement n1_reinstate --autonomy n1_tempo --claims n1_claims_scene --places statement_source_spans --place-view n1_place_view_ellipsis --situational n1_situational_joint --citation-name n1_citation_quoted --practical-v2 --occasions --interaction --choices --reference --moments --word-use --exchange --gesture --contrast --adjustment --outcomes n1_outcome_observed_edges
```

另开终端进行检查。原 API 依赖本机 18081。最后一项需兼容的 DirectML 与 PyTorch 环境。

```powershell
python -B -m natlife.word_adjustment_browser --port 18270 --tag repeat1
python -B -m natlife.word_contrast_browser --port 18270 --tag repeat1
python -B -m pytest -q tests/test_word_adjustment.py tests/test_foreground_slots.py
python -B -m natlife.dialogue_chain --tag current --foreground-slots 1
$env:PYTHONPATH=(Resolve-Path .tools/torch241).Path
python -B -m natlife.word_adjustment_gpu --tag repeat1 --name n1_word_adjustment_roles_context
```
